/*
 * =======================================================================================
 *
 *      Filename:  sysFeatures_nvidia_power.c
 *
 *      Description:  Interface to control Nvidia's power management for sysFeatures
 *
 *      Version:   5.5.2
 *      Released:  19.08.2026
 *
 *      Authors:  Thomas Gruber (tg), thomas.roehl@googlemail.com
 *                Michael Panzlaff, michael.panzlaff@fau.de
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


#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>


#include <sysFeatures_types.h>
#include <likwid.h>
#include <error.h>
#include <sysFeatures_intel.h>
#include <sysFeatures_common.h>
#include <sysFeatures_intel_rapl.h>
#include <access.h>
#include <registers.h>
#include <types.h>
#include <topology.h>
#include <bstrlib.h>

#define MAX_NUM_NVIDIA_SOCKETS 2

typedef struct {
    int hwmons[MAX_NUM_NVIDIA_SOCKETS];
} NvidiaPowerDomainInfo;


static char* sysft_nvidia_grace_grace_power_scanner = "Grace Power Socket %d";
static NvidiaPowerDomainInfo nvidia_grace_power_info = {{-1, -1}};
static char* sysft_nvidia_grace_cpu_power_scanner = "CPU Power Socket %d";
static NvidiaPowerDomainInfo nvidia_cpu_power_info = {{-1, -1}};
static char* sysft_nvidia_grace_sysio_power_scanner = "SysIO Power Socket %d";
static NvidiaPowerDomainInfo nvidia_sysio_power_info = {{-1, -1}};

static int sysft_nvidia_power_getter(int hwmon, const char* sysfsfile, char** value) {
    int err = 0;
    bstring filename = bformat("/sys/class/hwmon/hwmon%d/%s", hwmon, sysfsfile);
    DEBUG_PRINT(DEBUGLEV_DEVELOP, "Reading file %s", bdata(filename));
    #pragma GCC diagnostic ignored "-Wnonnull"
    if (!access(bdata(filename), R_OK))
    {
        bstring content = read_file(bdata(filename));
        btrimws(content);
        err = likwid_sysft_copystr(bdata(content), value);
        bdestroy(content);
    }
    else
    {
        err = -errno;
    }
    bdestroy(filename);
    return err;
}
static int sysft_nvidia_power_setter(int hwmon, const char* sysfsfile, const char* value) {
    int err = 0;
    bstring filename = bformat("/sys/class/hwmon/hwmon%d/%s", hwmon, sysfsfile);
    DEBUG_PRINT(DEBUGLEV_DEVELOP, "Writing '%s' to file %s", value, bdata(filename));
    #pragma GCC diagnostic ignored "-Wnonnull"
    err = likwid_sysft_write_file(bdata(filename), strlen(value), value);
    bdestroy(filename);
    return err;
}


static int sysft_nvidia_power_socket_hwmon(const LikwidDevice_t device, const NvidiaPowerDomainInfo* info, int* hwmon) {
    int err = 0;
    if (device && device->id.simple.id >= 0 && device->id.simple.id < MAX_NUM_NVIDIA_SOCKETS) {
        *hwmon = info->hwmons[device->id.simple.id];
        return 0;
    }
    return -EINVAL;
}

static int sysft_nvidia_power_sysfs_getter(const LikwidDevice_t device, char** value, const char* sysfsfile, const NvidiaPowerDomainInfo* info)
{
    if (!device || !value || (device->type != DEVICE_TYPE_SOCKET) || (!info))
    {
        return -EINVAL;
    }
    int hwmon = -1;
    int err = sysft_nvidia_power_socket_hwmon(device, info, &hwmon);
    if (err < 0 || hwmon < 0) {
        return err;
    }
    return sysft_nvidia_power_getter(info->hwmons[device->id.simple.id], sysfsfile, value);
}

static int sysft_nvidia_power_sysfs_setter(const LikwidDevice_t device, const char* value, const char* sysfsfile, const NvidiaPowerDomainInfo* info)
{
    if (!device || !value || (device->type != DEVICE_TYPE_SOCKET) || (!info))
    {
        return -EINVAL;
    }
    int hwmon = -1;
    int err = sysft_nvidia_power_socket_hwmon(device, info, &hwmon);
    if (err < 0 || hwmon < 0) {
        return err;
    }
    return sysft_nvidia_power_setter(info->hwmons[device->id.simple.id], sysfsfile, value);
}

static int sysft_nvidia_power_tester(int hwmon, const char* sysfsfile)
{
    int ret = 1;
    if (!sysfsfile)
    {
        return -EINVAL;
    }
    bstring filename = bformat("/sys/class/hwmon/hwmon%d/%s", hwmon, sysfsfile);
#pragma GCC diagnostic ignored "-Wnonnull"
    ret = access(bdata(filename), R_OK);
    bdestroy(filename);
    return (ret == 0);
}

static int nvidia_power_init(char* scanner, NvidiaPowerDomainInfo* infos) {
    DIR *dp = NULL;
    struct dirent *ep = NULL;
    int valid = 0;

    dp = opendir("/sys/class/hwmon");
    if (dp != NULL) {
        while ((ep = readdir(dp))) {
            if ( (strncmp(ep->d_name, "hwmon", 5) == 0))
            {
                int hwmon = -1;
                int c = sscanf(ep->d_name, "hwmon%d", &hwmon);
                if (c == 1 && hwmon >= 0) {
                    bstring namefile = bformat("/sys/class/hwmon/%s/power1_oem_info", ep->d_name);
                    #pragma GCC diagnostic ignored "-Wnonnull"
                    if (!access(bdata(namefile), R_OK)) {
                        bstring content = read_file(bdata(namefile));
                        btrimws(content);
                        int socket = -1;
                        c = sscanf(bdata(content), scanner, &socket);
                        if (c == 1 && socket >= 0 && socket < MAX_NUM_NVIDIA_SOCKETS) {
                            infos->hwmons[socket] = hwmon;
                            valid++;
                        }
                    }
                }
            }
        }
        closedir(dp);
    }
    CpuTopology_t cputopo = get_cpuTopology();

    if (valid != cputopo->numSockets) {
        return -EFAULT;
    }
    return 0;
}




// Grace Power Socket *

static int sysft_nvidia_grace_grace_power_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_average", &nvidia_grace_power_info);
}

static int sysft_nvidia_grace_grace_interval_min_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_interval_min", &nvidia_grace_power_info);
}

static int sysft_nvidia_grace_grace_interval_max_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_interval_max", &nvidia_grace_power_info);
}

static int sysft_nvidia_grace_grace_interval_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_average_interval", &nvidia_grace_power_info);
}

static int sysft_nvidia_grace_grace_interval_setter(const LikwidDevice_t device, const char* value) {
    char *min_s = NULL;
    char *max_s = NULL;
    int err = sysft_nvidia_grace_grace_interval_min_getter(device, &min_s);
    if (err < 0) {
        return err;
    }
    err = sysft_nvidia_grace_grace_interval_max_getter(device, &max_s);
    if (err < 0) {
        free(min_s);
        return err;
    }
    uint64_t value_u = 0;
    err = likwid_sysft_string_to_uint64(value, &value_u);
    if (err < 0) {
        free(min_s);
        free(max_s);
        return err;
    }
    uint64_t min_u = 0;
    err = likwid_sysft_string_to_uint64(min_s, &min_u);
    if (err < 0) {
        free(min_s);
        free(max_s);
        return err;
    }
    uint64_t max_u = 0;
    err = likwid_sysft_string_to_uint64(max_s, &max_u);
    if (err < 0) {
        free(min_s);
        free(max_s);
        return err;
    }
    free(min_s);
    free(max_s);
    if (value_u < min_u || value_u > max_u) {
        return -EINVAL;
    }
    return sysft_nvidia_power_sysfs_setter(device, value, "power1_average_interval", &nvidia_grace_power_info);
}

static int sysft_nvidia_grace_grace_accuracy_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_accuracy", &nvidia_grace_power_info);
}

static int sysft_nvidia_grace_grace_powercap_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_cap", &nvidia_grace_power_info);
}

static int sysft_nvidia_grace_grace_powercap_setter(const LikwidDevice_t device, const char* value) {
    return sysft_nvidia_power_sysfs_setter(device, value, "power1_cap", &nvidia_grace_power_info);
}

static int sysft_nvidia_grace_grace_powercap_tester(void) {
    if (nvidia_grace_power_info.hwmons[0] < 0) {
        return 0;
    }
    return sysft_nvidia_power_tester(nvidia_grace_power_info.hwmons[0], "power1_cap");
}

typedef enum {
    SYSFT_NVIDIA_POWER_OFF_POWER = 0,
    SYSFT_NVIDIA_POWER_OFF_INTERVAL,
    SYSFT_NVIDIA_POWER_OFF_INTERVAL_MIN,
    SYSFT_NVIDIA_POWER_OFF_INTERVAL_MAX,
    SYSFT_NVIDIA_POWER_OFF_ACCURACY,
    SYSFT_NVIDIA_POWER_OFF_POWERCAP,
} sysft_nvidia_power_offsets;

static _SysFeature sysft_nvidia_grace_grace_power_features[] = {
    [SYSFT_NVIDIA_POWER_OFF_POWER] = {"grace_power", "nvidia", "Current power consumption (Grace Power)", sysft_nvidia_grace_grace_power_getter, NULL, DEVICE_TYPE_SOCKET, NULL, "uW"},
    [SYSFT_NVIDIA_POWER_OFF_INTERVAL] = {"grace_interval", "nvidia", "Measurement duration for current power consumption (Grace Power)", sysft_nvidia_grace_grace_interval_getter, sysft_nvidia_grace_grace_interval_setter, DEVICE_TYPE_SOCKET, NULL, "ms"},
    [SYSFT_NVIDIA_POWER_OFF_INTERVAL_MIN] = {"grace_interval_min", "nvidia", "Minimal measurement duration for current power consumption (Grace Power)", sysft_nvidia_grace_grace_interval_min_getter, NULL, DEVICE_TYPE_SOCKET, NULL, "ms"},
    [SYSFT_NVIDIA_POWER_OFF_INTERVAL_MAX] = {"grace_interval_max", "nvidia", "Maximal measurement duration for current power consumption (Grace Power)", sysft_nvidia_grace_grace_interval_max_getter, NULL, DEVICE_TYPE_SOCKET, NULL, "ms"},
    [SYSFT_NVIDIA_POWER_OFF_ACCURACY] = {"grace_accuracy", "nvidia", "Current measurement accuracy (Grace Power)", sysft_nvidia_grace_grace_accuracy_getter, NULL, DEVICE_TYPE_SOCKET, NULL, "%"},
    [SYSFT_NVIDIA_POWER_OFF_POWERCAP] = {"grace_powercap", "nvidia", "Current power capping value (Grace Power)", sysft_nvidia_grace_grace_powercap_getter, sysft_nvidia_grace_grace_powercap_setter, DEVICE_TYPE_SOCKET, sysft_nvidia_grace_grace_powercap_tester, "uW"},
};

static const _SysFeatureList sysft_nvidia_grace_grace_power_feature_list = {
    .num_features = ARRAY_COUNT(sysft_nvidia_grace_grace_power_features),
    .tester = NULL,
    .features = sysft_nvidia_grace_grace_power_features,
};

// CPU Power Socket *

static int sysft_nvidia_grace_cpu_power_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_average", &nvidia_cpu_power_info);
}

static int sysft_nvidia_grace_cpu_interval_min_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_interval_min", &nvidia_cpu_power_info);
}

static int sysft_nvidia_grace_cpu_interval_max_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_interval_max", &nvidia_cpu_power_info);
}

static int sysft_nvidia_grace_cpu_interval_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_average_interval", &nvidia_cpu_power_info);
}

static int sysft_nvidia_grace_cpu_interval_setter(const LikwidDevice_t device, const char* value) {
    char *min_s = NULL;
    char *max_s = NULL;
    int err = sysft_nvidia_grace_cpu_interval_min_getter(device, &min_s);
    if (err < 0) {
        return err;
    }
    err = sysft_nvidia_grace_cpu_interval_max_getter(device, &max_s);
    if (err < 0) {
        free(min_s);
        return err;
    }
    uint64_t value_u = 0;
    err = likwid_sysft_string_to_uint64(value, &value_u);
    if (err < 0) {
        free(min_s);
        free(max_s);
        return err;
    }
    uint64_t min_u = 0;
    err = likwid_sysft_string_to_uint64(min_s, &min_u);
    if (err < 0) {
        free(min_s);
        free(max_s);
        return err;
    }
    uint64_t max_u = 0;
    err = likwid_sysft_string_to_uint64(max_s, &max_u);
    if (err < 0) {
        free(min_s);
        free(max_s);
        return err;
    }
    free(min_s);
    free(max_s);
    if (value_u < min_u || value_u > max_u) {
        return -EINVAL;
    }
    return sysft_nvidia_power_sysfs_setter(device, value, "power1_average_interval", &nvidia_cpu_power_info);
}

static int sysft_nvidia_grace_cpu_accuracy_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_accuracy", &nvidia_cpu_power_info);
}

static int sysft_nvidia_grace_cpu_powercap_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_cap", &nvidia_cpu_power_info);
}

static int sysft_nvidia_grace_cpu_powercap_setter(const LikwidDevice_t device, const char* value) {
    return sysft_nvidia_power_sysfs_setter(device, value, "power1_cap", &nvidia_cpu_power_info);
}

static int sysft_nvidia_grace_cpu_powercap_tester(void) {
    if (nvidia_cpu_power_info.hwmons[0] < 0) {
        return 0;
    }
    return sysft_nvidia_power_tester(nvidia_cpu_power_info.hwmons[0], "power1_cap");
}


static _SysFeature sysft_nvidia_grace_cpu_power_features[] = {
    [SYSFT_NVIDIA_POWER_OFF_POWER] = {"cpu_power", "nvidia", "Current power consumption (CPU Power)", sysft_nvidia_grace_cpu_power_getter, NULL, DEVICE_TYPE_SOCKET, NULL, "uW"},
    [SYSFT_NVIDIA_POWER_OFF_INTERVAL] = {"cpu_interval", "nvidia", "Measurement duration for current power consumption (CPU Power)", sysft_nvidia_grace_cpu_interval_getter, sysft_nvidia_grace_cpu_interval_setter, DEVICE_TYPE_SOCKET, NULL, "ms"},
    [SYSFT_NVIDIA_POWER_OFF_INTERVAL_MIN] = {"cpu_interval_min", "nvidia", "Minimal measurement duration for current power consumption (CPU Power)", sysft_nvidia_grace_cpu_interval_min_getter, NULL, DEVICE_TYPE_SOCKET, NULL, "ms"},
    [SYSFT_NVIDIA_POWER_OFF_INTERVAL_MAX] = {"cpu_interval_max", "nvidia", "Maximal measurement duration for current power consumption (CPU Power)", sysft_nvidia_grace_cpu_interval_max_getter, NULL, DEVICE_TYPE_SOCKET, NULL, "ms"},
    [SYSFT_NVIDIA_POWER_OFF_ACCURACY] = {"cpu_accuracy", "nvidia", "Current measurement accuracy (CPU Power)", sysft_nvidia_grace_cpu_accuracy_getter, NULL, DEVICE_TYPE_SOCKET, NULL, "%"},
    [SYSFT_NVIDIA_POWER_OFF_POWERCAP] = {"cpu_powercap", "nvidia", "Current power capping value (CPU Power)", sysft_nvidia_grace_cpu_powercap_getter, sysft_nvidia_grace_cpu_powercap_setter, DEVICE_TYPE_SOCKET, sysft_nvidia_grace_cpu_powercap_tester, "uW"},
};

static const _SysFeatureList sysft_nvidia_grace_cpu_power_feature_list = {
    .num_features = ARRAY_COUNT(sysft_nvidia_grace_cpu_power_features),
    .tester = NULL,
    .features = sysft_nvidia_grace_cpu_power_features,
};

// SysIO Power Socket *

static int sysft_nvidia_grace_sysio_power_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_average", &nvidia_sysio_power_info);
}

static int sysft_nvidia_grace_sysio_interval_min_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_interval_min", &nvidia_sysio_power_info);
}

static int sysft_nvidia_grace_sysio_interval_max_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_interval_max", &nvidia_sysio_power_info);
}

static int sysft_nvidia_grace_sysio_interval_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_average_interval", &nvidia_sysio_power_info);
}

static int sysft_nvidia_grace_sysio_interval_setter(const LikwidDevice_t device, const char* value) {
    char *min_s = NULL;
    char *max_s = NULL;
    int err = sysft_nvidia_grace_sysio_interval_min_getter(device, &min_s);
    if (err < 0) {
        return err;
    }
    err = sysft_nvidia_grace_sysio_interval_max_getter(device, &max_s);
    if (err < 0) {
        free(min_s);
        return err;
    }
    uint64_t value_u = 0;
    err = likwid_sysft_string_to_uint64(value, &value_u);
    if (err < 0) {
        free(min_s);
        free(max_s);
        return err;
    }
    uint64_t min_u = 0;
    err = likwid_sysft_string_to_uint64(min_s, &min_u);
    if (err < 0) {
        free(min_s);
        free(max_s);
        return err;
    }
    uint64_t max_u = 0;
    err = likwid_sysft_string_to_uint64(max_s, &max_u);
    if (err < 0) {
        free(min_s);
        free(max_s);
        return err;
    }
    free(min_s);
    free(max_s);
    if (value_u < min_u || value_u > max_u) {
        return -EINVAL;
    }
    return sysft_nvidia_power_sysfs_setter(device, value, "power1_average_interval", &nvidia_sysio_power_info);
}

static int sysft_nvidia_grace_sysio_accuracy_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_accuracy", &nvidia_sysio_power_info);
}

static int sysft_nvidia_grace_sysio_powercap_getter(const LikwidDevice_t device, char** value) {
    return sysft_nvidia_power_sysfs_getter(device, value, "power1_cap", &nvidia_sysio_power_info);
}

static int sysft_nvidia_grace_sysio_powercap_setter(const LikwidDevice_t device, const char* value) {
    return sysft_nvidia_power_sysfs_setter(device, value, "power1_cap", &nvidia_sysio_power_info);
}

static int sysft_nvidia_grace_sysio_powercap_tester(void) {
    if (nvidia_sysio_power_info.hwmons[0] < 0) {
        return 0;
    }
    return sysft_nvidia_power_tester(nvidia_sysio_power_info.hwmons[0], "power1_cap");
}



static _SysFeature sysft_nvidia_grace_sysio_power_features[] = {
    [SYSFT_NVIDIA_POWER_OFF_POWER] = {"sysio_power", "nvidia", "Current power consumption (SysIO Power)", sysft_nvidia_grace_sysio_power_getter, NULL, DEVICE_TYPE_SOCKET, NULL, "uW"},
    [SYSFT_NVIDIA_POWER_OFF_INTERVAL] = {"sysio_interval", "nvidia", "Measurement duration for current power consumption (SysIO Power)", sysft_nvidia_grace_sysio_interval_getter, sysft_nvidia_grace_sysio_interval_setter, DEVICE_TYPE_SOCKET, NULL, "ms"},
    [SYSFT_NVIDIA_POWER_OFF_INTERVAL_MIN] = {"sysio_interval_min", "nvidia", "Minimal measurement duration for current power consumption (SysIO Power)", sysft_nvidia_grace_sysio_interval_min_getter, NULL, DEVICE_TYPE_SOCKET, NULL, "ms"},
    [SYSFT_NVIDIA_POWER_OFF_INTERVAL_MAX] = {"sysio_interval_max", "nvidia", "Maximal measurement duration for current power consumption (SysIO Power)", sysft_nvidia_grace_sysio_interval_max_getter, NULL, DEVICE_TYPE_SOCKET, NULL, "ms"},
    [SYSFT_NVIDIA_POWER_OFF_ACCURACY] = {"sysio_accuracy", "nvidia", "Current measurement accuracy (SysIO Power)", sysft_nvidia_grace_sysio_accuracy_getter, NULL, DEVICE_TYPE_SOCKET, NULL, "%"},
    [SYSFT_NVIDIA_POWER_OFF_POWERCAP] = {"sysio_powercap", "nvidia", "Current power capping value (SysIO Power)", sysft_nvidia_grace_sysio_powercap_getter, sysft_nvidia_grace_sysio_powercap_setter, DEVICE_TYPE_SOCKET, sysft_nvidia_grace_sysio_powercap_tester, "uW"},
};

static const _SysFeatureList sysft_nvidia_grace_sysio_power_feature_list = {
    .num_features = ARRAY_COUNT(sysft_nvidia_grace_sysio_power_features),
    .tester = NULL,
    .features = sysft_nvidia_grace_sysio_power_features,
};


/* Init function */

int likwid_sysft_init_nvidia_grace_power(_SysFeatureList* out)
{
    int err = 0;
    if (nvidia_power_init(sysft_nvidia_grace_grace_power_scanner, &nvidia_grace_power_info) == 0)
    {
        DEBUG_PRINT(DEBUGLEV_INFO, "Register Nvidia Grace Power domain");
        bstring write_testfile = bformat("/sys/class/hwmon/hwmon%d/power1_average_interval", nvidia_grace_power_info.hwmons[0]);
        if (access(bdata(write_testfile), W_OK)) { // not writable
            sysft_nvidia_grace_grace_power_features[SYSFT_NVIDIA_POWER_OFF_INTERVAL].setter = NULL;
            sysft_nvidia_grace_grace_power_features[SYSFT_NVIDIA_POWER_OFF_POWERCAP].setter = NULL;
            DEBUG_PRINT(DEBUGLEV_INFO, "Disabling setters for Nvidia Grace Power domain");
        }
        bdestroy(write_testfile);
        err = likwid_sysft_register_features(out, &sysft_nvidia_grace_grace_power_feature_list);
        if (err < 0)
        {
            DEBUG_PRINT(DEBUGLEV_INFO, "Nvidia Grace Power domain not supported");
        }
    }
    else
    {
        DEBUG_PRINT(DEBUGLEV_INFO, "Nvidia Grace Power domain not supported");
    }

    if (nvidia_power_init(sysft_nvidia_grace_cpu_power_scanner, &nvidia_cpu_power_info) == 0)
    {
        DEBUG_PRINT(DEBUGLEV_INFO, "Register Nvidia Grace CPU domain");
        bstring write_testfile = bformat("/sys/class/hwmon/hwmon%d/power1_average_interval", nvidia_cpu_power_info.hwmons[0]);
        if (access(bdata(write_testfile), W_OK)) { // not writable
            sysft_nvidia_grace_cpu_power_features[SYSFT_NVIDIA_POWER_OFF_INTERVAL].setter = NULL;
            sysft_nvidia_grace_cpu_power_features[SYSFT_NVIDIA_POWER_OFF_POWERCAP].setter = NULL;
            DEBUG_PRINT(DEBUGLEV_INFO, "Disabling setters for Nvidia Grace CPU domain");
        }
        bdestroy(write_testfile);
        err = likwid_sysft_register_features(out, &sysft_nvidia_grace_cpu_power_feature_list);
        if (err < 0)
        {
            DEBUG_PRINT(DEBUGLEV_INFO, "Nvidia Grace CPU domain not supported");
        }
    }
    else
    {
        DEBUG_PRINT(DEBUGLEV_INFO, "Nvidia Grace CPU domain not supported");
    }

    if (nvidia_power_init(sysft_nvidia_grace_sysio_power_scanner, &nvidia_sysio_power_info) == 0)
    {
        DEBUG_PRINT(DEBUGLEV_INFO, "Register Nvidia Grace SysIO domain");
        bstring write_testfile = bformat("/sys/class/hwmon/hwmon%d/power1_average_interval", nvidia_sysio_power_info.hwmons[0]);
        if (access(bdata(write_testfile), W_OK)) { // not writable
            sysft_nvidia_grace_sysio_power_features[SYSFT_NVIDIA_POWER_OFF_INTERVAL].setter = NULL;
            sysft_nvidia_grace_sysio_power_features[SYSFT_NVIDIA_POWER_OFF_POWERCAP].setter = NULL;
            DEBUG_PRINT(DEBUGLEV_INFO, "Disabling setters for Nvidia Grace SysIO domain");
        }
        bdestroy(write_testfile);
        err = likwid_sysft_register_features(out, &sysft_nvidia_grace_sysio_power_feature_list);
        if (err < 0)
        {
            DEBUG_PRINT(DEBUGLEV_INFO, "Nvidia Grace SysIO domain not supported");
        }
    }
    else
    {
        DEBUG_PRINT(DEBUGLEV_INFO, "Nvidia Grace SysIO domain not supported");
    }
    return 0;
}

