/*
 * =======================================================================================
 *
 *      Filename:  sysFeatures_linux_perf_event.c
 *
 *      Description:  Interface to control perf_event with sysFeatures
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

#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <unistd.h>

#include <sysFeatures_types.h>
#include <likwid.h>
#include <error.h>
#include <sysFeatures_common.h>
#include <sysFeatures_linux_perf_event.h>
#include <bstrlib.h>
#include <bstrlib_helper.h>
#include <types.h>

#define SYSFT_LINUX_PERF_EVENT_MAX_PARANOID 3

static int sysft_linux_perf_event_procfs_getter(const LikwidDevice_t device, char** value, const char* sysfsfile)
{
    int err = 0;
    if ((!device) || (!value) || (!sysfsfile) || (device->type != DEVICE_TYPE_NODE))
    {
        return -EINVAL;
    }
    bstring filename = bformat("/proc/sys/kernel/%s", sysfsfile);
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
        err = errno;
    }
    bdestroy(filename);
    return err;
}

static int sysft_linux_perf_event_procfs_tester_readable(const char* sysfsfile)
{
    int ret = 1;
    if (!sysfsfile)
    {
        return -EINVAL;
    }
    bstring filename = bformat("/proc/sys/kernel/%s", sysfsfile);
#pragma GCC diagnostic ignored "-Wnonnull"
    ret = access(bdata(filename), R_OK);
    bdestroy(filename);
    return (ret == 0);
}

static int sysft_linux_perf_event_procfs_tester_writable(const char* sysfsfile)
{
    int ret = 1;
    if (!sysfsfile)
    {
        return -EINVAL;
    }
    bstring filename = bformat("/proc/sys/kernel/%s", sysfsfile);
#pragma GCC diagnostic ignored "-Wnonnull"
    ret = access(bdata(filename), W_OK);
    bdestroy(filename);
    return (ret == 0);
}

static int sysft_linux_perf_event_paranoid_getter(const LikwidDevice_t device, char** value)
{
    return sysft_linux_perf_event_procfs_getter(device, value, "perf_event_paranoid");
}

static int sysft_linux_perf_event_paranoid_setter(const LikwidDevice_t device, const char* value)
{
    int value_i = atoi(value);
    if (value_i < -1 || value_i > SYSFT_LINUX_PERF_EVENT_MAX_PARANOID) {
        return -EINVAL;
    }
    bstring filename = bfromcstr("/proc/sys/kernel/perf_event_paranoid");
    int err = likwid_sysft_write_file(bdata(filename), strlen(value), value);
    return err;
}

static int sysft_linux_perf_event_paranoid_test()
{
    return sysft_linux_perf_event_procfs_tester_readable("perf_event_paranoid");
}


static _SysFeature sysft_linux_perf_event_features[] = {
    {"perf_event_paranoid", "os", "Current state of perf_event_paranoid setting", sysft_linux_perf_event_paranoid_getter, sysft_linux_perf_event_paranoid_setter, DEVICE_TYPE_NODE, sysft_linux_perf_event_paranoid_test, NULL},
};

static const _SysFeatureList sysft_linux_perf_event_feature_list = {
    .num_features = ARRAY_COUNT(sysft_linux_perf_event_features),
    .tester = sysft_linux_perf_event_paranoid_test,
    .features = sysft_linux_perf_event_features,
};

int likwid_sysft_init_linux_perf_event(_SysFeatureList* out)
{
    if (sysft_linux_perf_event_paranoid_test())
    {
        if (!sysft_linux_perf_event_procfs_tester_writable("perf_event_paranoid")) {
            sysft_linux_perf_event_features[0].setter = NULL;
        }
        DEBUG_PRINT(DEBUGLEV_INFO, "Register Linux perf_event");
        return likwid_sysft_register_features(out, &sysft_linux_perf_event_feature_list);
    }
    return 0;
}


