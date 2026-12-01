/*
 * =======================================================================================
 *
 *      Filename:  pthread-overload.c
 *
 *      Description:  Overloaded library for pthread_create call. 
 *                    Implements pinning of threads together with likwid-pin.
 *
 *      Version:   5.5.2
 *      Released:  19.08.2026
 *
 *      Author:  Jan Treibig (jt), jan.treibig@gmail.com
 *      Project:  likwid
 *
 *      Copyright (C) 2016 RRZE, University Erlangen-Nuremberg
 *
 *      This program is free software: you can redistribute it and/or modify it under
 *      the terms of the GNU General Public License as published by the Free Software
 *      Foundation, either version 3 of the License, or (at your option) any later
 *      version.
 *
 *      This program is distributed in the hope that it will be useful, but WITHOUT ANY
 *      WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
 *      PARTICULAR PURPOSE.  See the GNU General Public License for more details.
 *
 *      You should have received a copy of the GNU General Public License along with
 *      this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 * =======================================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <dlfcn.h>
#include <sched.h>
#include <sys/types.h>
#include <errno.h>
#include <dirent.h>
#include <unistd.h>
#include <string.h>
#include <sys/syscall.h>
#include <pthread.h>

#ifdef COLOR
#include <textcolor.h>
#endif

#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)
#define LLU_CAST  (unsigned long long)

#define gettid() syscall(SYS_gettid)

extern int pthread_setaffinity_np(pthread_t thread, size_t cpusetsize, const cpu_set_t *cpuset);

static char * sosearchpaths[] = {
#ifdef LIBPTHREAD
    TOSTRING(LIBPTHREAD),
#endif
    "/lib64/tls/libpthread.so.0",/* sles9 x86_64 */
    "libpthread.so.0",           /* Ubuntu */
    NULL
};


#ifdef COLOR
#define color_print(format,...) do { \
        color_on(BRIGHT, COLOR); \
        printf(format, ##__VA_ARGS__); \
        color_reset(); \
    } while(0)
#else
#define color_print(format,...) do { \
        printf(format, ##__VA_ARGS__); \
    } while(0)
#endif

static int *pin_ids = NULL;
static int ncpus = 0;
static uint64_t skipMask = 0x0;
static int silent = 0;
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;


void __attribute__((constructor (103))) init_pthread_overload(void)
{
    char *str = NULL, *pinstr = NULL;
    char *token = NULL, *saveptr = NULL;
    char *delimiter = ",";
    int i = 0, ret = 0;
    static long avail_cpus = 0;
    avail_cpus = sysconf(_SC_NPROCESSORS_CONF);
    pin_ids = malloc(avail_cpus * sizeof(int));
    memset(pin_ids, 0, avail_cpus * sizeof(int));
    str = getenv("LIKWID_PIN");
    if (str != NULL)
    {
        pinstr = malloc((strlen(str)+2) * sizeof(char));
        if (!pinstr)
        {
            free(pin_ids);
            pin_ids = NULL;
            return;
        }
        ret = snprintf(pinstr, (strlen(str)+1), "%s", str);
        if (ret <= 0)
        {
            free(pin_ids);
            pin_ids = NULL;
            return;
        }
        pinstr[ret] = '\0';
        saveptr = pinstr;
        token = pinstr;
        while (token)
        {
            token = strtok_r(saveptr, delimiter ,&saveptr);
            if (token)
            {
                ncpus++;
                pin_ids[i++] = strtoul(token, &token, 10);
            }
        }
        free(pinstr);
    }
    str = getenv("LIKWID_SKIP");
    if (str != NULL)
    {
        skipMask = strtoul(str, &str, 16);
    }

    if (getenv("LIKWID_SILENT") != NULL)
    {
        silent = 1;
    }

}

static int resolve_binpath(const char* exec, int len, char* abspath) {
    char path[1023] = { '\0' };
    char* str = NULL, *saveptr1 = NULL;
    int j = 0;

    if (exec[0] == '/') {
        strncpy(abspath, exec, len - 1);
        return 0;
    }
    char* PATH_copy = strdup(getenv("PATH"));

    for (j = 0, str = PATH_copy; ; j++, str = NULL) {
        char* token = strtok_r(str, ":", &saveptr1);
        if (token) {
            int ret = snprintf(path, 1022, "%s/%s", token, exec);
            if (ret > 0) {
                path[ret] = '\0';
                if (!access(path, X_OK)) {
                    strncpy(abspath, path, len - 1);
                    free(PATH_copy);
                    return 0;
                }
            }
        } else {
            break;
        }
    }

    if (!access(exec, X_OK)) {
        strncpy(abspath, exec, len - 1);
        free(PATH_copy);
        return 0;
    }
    free(PATH_copy);
    return -ENOENT;
}

static int resolve_libpath(const char* lib, int len, char* abspath) {
    char path[1023] = { '\0' };
    char* str = NULL, *saveptr1 = NULL;
    int j = 0;

    if (lib[0] == '/') {
        strncpy(abspath, lib, len - 1);
        return 0;
    }
    char* PATH_copy = strdup(getenv("LD_LIBRARY_PATH"));

    for (j = 0, str = PATH_copy; ; j++, str = NULL) {
        char* token = strtok_r(str, ":", &saveptr1);
        if (token) {
            int ret = snprintf(path, 1022, "%s/%s", token, lib);
            if (ret > 0) {
                path[ret] = '\0';
                if (!access(path, R_OK)) {
                    strncpy(abspath, path, len - 1);
                    free(PATH_copy);
                    return 0;
                }
            }
        } else {
            break;
        }
    }

    if (!access(lib, R_OK)) {
        strncpy(abspath, lib, len - 1);
        free(PATH_copy);
        return 0;
    }

    free(PATH_copy);
    return -ENOENT;
}

int __attribute__ ((visibility ("default") ))
pthread_create(pthread_t* thread,
        const pthread_attr_t* attr,
        void* (*start_routine)(void *),
        void * arg)
{
    void *handle;
    char *error;
    int (*rptc) (pthread_t *, const pthread_attr_t *, void* (*start_routine)(void *), void *);
    int ret;
    static int reallpthrindex = 0;
    static int npinned = 0;
    static int ncalled = 0;
    static int overflow = 0;
    static int overflowed = 0;
    static long online_cpus = 0;
    static int shepherd = 0;
    online_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    pthread_mutex_lock(&mutex);

    /* On first entry: Get Evironment Variable and initialize pin_ids */
    if (ncalled == 0 && pin_ids != NULL)
    {
        char* str = NULL;
        cpu_set_t cpuset;

        if (!silent)
        {
            color_print("[pthread wrapper] \n");
        }

        str = getenv("LIKWID_PIN");
        if (str != NULL)
        {
            CPU_ZERO(&cpuset);
            CPU_SET(pin_ids[ncpus-1], &cpuset);
            ret = sched_setaffinity(getpid(), sizeof(cpu_set_t), &cpuset);
            if (!silent)
            {
                color_print("[pthread wrapper] MAIN -> %d\n",pin_ids[ncpus-1]);
            }
            //ncpus--; /* last ID is the first (the process was pinned to) */
        }
        else
        {
            color_print("[pthread wrapper] ERROR: Environment Variabel LIKWID_PIN not set!\n");
        }

        if (!silent)
        {
            color_print("[pthread wrapper] PIN_MASK: ");

            for (int i=0;i<ncpus-1;i++)
            {
                color_print("%d->%d  ",i,pin_ids[i]);
            }
            color_print("\n[pthread wrapper] SKIP MASK: 0x%llX\n",LLU_CAST skipMask);
        }

        overflow = ncpus-1;
    }
    Dl_info info;
    if (ncalled == 0 && dladdr(start_routine, &info) > 0)
    {
        FILE* fpipe;
        char cmd[512];
        char buff[512];
        char file[64];
        char abspath[1024] = { '\0' };
        char wrapper[1024] = { '\0' };
        char grepper[1024] = { '\0' };
        unsigned int ptr = ((void*)start_routine) - info.dli_fbase;
        int got_skipmask = 0;

        int err = resolve_binpath(info.dli_fname, 1024, (char*)abspath);
        if (err == 0) {
            buff[0] = '\0';
            snprintf(file, sizeof(file), "/tmp/likwidpin.%ld", gettid());
            err = resolve_binpath("nm", 1024, (char*) wrapper);
            if (err == 0)  {
                err = resolve_binpath("grep", 1024, (char*) grepper);
                if (err == 0) {
                    snprintf(cmd, sizeof(cmd), "%s %s 2>/dev/null | %s %x > %s",
                                 wrapper, abspath, grepper, ptr, file);
                    ret = system(cmd);
                    fpipe = fopen(file, "r");
                    if (!fpipe)
                    {
                        //fprintf(stderr, "Problems reading symbols for shepherd thread detection with nm: %s\n", strerror(errno));
                    }
                    else
                    {
                        if (fgets(buff, sizeof(buff), fpipe) == NULL) {
                            // TODO, how should we handle this error correctly?
                            //fprintf(stderr, "Problems reading symbols for shepherd thread detection with nm\n");
                            fclose(fpipe);
                        } else {
                            char* tmp = strstr(buff, "monitor");
                            if (tmp != NULL)
                            {
                                shepherd = 1;
                                skipMask |= 1ULL<<(ncalled);
                            }
                            fclose(fpipe);
                            snprintf(cmd, 511, "rm -f %s 2>/dev/null", file);
                            ret = system(cmd);
                            got_skipmask = 1;
                        }
                    }
                }
            }
            if (!got_skipmask) {
                err = resolve_binpath("addr2line", 1024, (char*) wrapper);
                if (err == 0) {
                    snprintf(cmd, sizeof(cmd), "%s -e %s -f %x 2>/dev/null > %s",
                             wrapper, abspath, ptr, file);
                    ret = system(cmd);
                    fpipe = fopen(file, "r");
                    if (!fpipe)
                    {
                        //fprintf(stderr, "Problems reading symbols for shepherd thread detection with addr2line: %s\n", strerror(errno));
                    }
                    else
                    {
                        if (fgets(buff, sizeof(buff), fpipe) == NULL) {
                            // TODO, how should we handle this error correctly?
                            //fprintf(stderr, "Problems reading symbols for shepherd thread detection with addr2line\n");
                            fclose(fpipe);
                        } else {
                            char* tmp = strstr(buff, "monitor");
                            if (tmp != NULL)
                            {
                                shepherd = 1;
                                skipMask |= 1ULL<<(ncalled);
                            }
                            fclose(fpipe);
                            snprintf(cmd, 511, "rm -f %s 2>/dev/null", file);
                            ret = system(cmd);
                            got_skipmask = 1;
                        }
                    }
                }
            }
            if ((!got_skipmask) && (!silent)) {
                fprintf(stderr, "Problems reading symbols for shepherd thread detection\n");
            }
        } else {
            if (!silent)
                fprintf(stderr, "Failed to determine absolute path of %s\n", info.dli_fname);
        }
    }

    /* Handle dll related stuff */
    do
    {
        handle = dlopen(sosearchpaths[reallpthrindex], RTLD_LAZY);
        if (handle)
        {
            break;
        }
        if (sosearchpaths[reallpthrindex] != NULL)
        {
            reallpthrindex++;
        }
    }

    while (sosearchpaths[reallpthrindex] != NULL);

    if (!handle)
    {
        color_print("%s\n", dlerror());
        pthread_mutex_unlock(&mutex);
        return -1;
    }

    dlerror();    /* Clear any existing error */
    rptc = dlsym(handle, "pthread_create");

    if ((error = dlerror()) != NULL)
    {
        color_print("%s\n", error);
        pthread_mutex_unlock(&mutex);
        return -2;
    }

    ret = (*rptc)(thread, attr, start_routine, arg);

    /* After thread creation pin the thread */
    if (ret == 0)
    {
        cpu_set_t cpuset;

        if ((ncalled<64) && (skipMask&(1ULL<<(ncalled))))
        {
            CPU_ZERO(&cpuset);
            for (int i=0; i<online_cpus; i++)
                CPU_SET(i, &cpuset);
            pthread_setaffinity_np(*thread, sizeof(cpu_set_t), &cpuset);
            if (!silent)
            {
                if (shepherd)
                    color_print("\tthreadid %lu -> SKIP SHEPHERD\n", *thread);
                else
                    color_print("\tthreadid %lu -> SKIP \n", *thread);
                shepherd = 0;
            }
        }
        else
        {
            CPU_ZERO(&cpuset);
            CPU_SET(pin_ids[npinned%ncpus], &cpuset);
            pthread_setaffinity_np(*thread, sizeof(cpu_set_t), &cpuset);
            if ((npinned == overflow) && (!overflowed))
            {
                if (!silent)
                {
                    color_print("Roundrobin placement triggered\n\tthreadid %lu -> hwthread %d - OK", *thread, pin_ids[npinned%ncpus]);
                }
                overflowed = 1;
                npinned = (npinned+1)%ncpus;
            }
            else
            {
                if (!silent)
                {
                    color_print("\tthreadid %lu -> hwthread %d - OK", *thread, pin_ids[npinned%ncpus]);
                }
                npinned++;
                if ((npinned >= ncpus) && (overflowed))
                {
                    npinned = 0;
                }
            }

            if (!silent)
            {
                color_print("\n");
            }
        }
    }

    fflush(stdout);
    ncalled++;
    dlclose(handle);
    pthread_mutex_unlock(&mutex);

    return ret;
}

void __attribute__((destructor (103))) close_pthread_overload(void)
{
    free(pin_ids);
}

