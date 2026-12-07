/*
 * =======================================================================================
 *
 *      Filename:  sysFeatures_linux_numa_balancing.c
 *
 *      Description:  Interface to control Transparent Huge Pages (THP) for sysFeatures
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
#include <sysFeatures_linux_hugepages.h>
#include <bstrlib.h>
#include <bstrlib_helper.h>
#include <types.h>

static int sysft_hugepages_sysfs_getter(const LikwidDevice_t device, char** value, const char* sysfsfile)
{
    int err = 0;
    if ((!device) || (!value) || (!sysfsfile) || (device->type != DEVICE_TYPE_NODE))
    {
        return -EINVAL;
    }
    bstring filename = bformat("/sys/kernel/mm/transparent_hugepage/%s", sysfsfile);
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

static int sysft_hugepages_sysfs_setter(const LikwidDevice_t device, const char* value, const char* sysfsfile) {
    int err = 0;
    bstring filename = bformat("/sys/kernel/mm/transparent_hugepage/%s", sysfsfile);
    DEBUG_PRINT(DEBUGLEV_DEVELOP, "Writing '%s' to file %s", value, bdata(filename));
#pragma GCC diagnostic ignored "-Wnonnull"
    err = likwid_sysft_write_file(bdata(filename), strlen(value), value);
    bdestroy(filename);
    return err;
}

static int hugepages_sysfs_list_getter(const LikwidDevice_t device, struct bstrList** valueList, const char* sysfsfile)
{
    int err = 0;
    if ((!device) || (!valueList) || (!sysfsfile) || (device->type != DEVICE_TYPE_NODE))
    {
        return -EINVAL;
    }
    bstring filename = bformat("/sys/kernel/mm/transparent_hugepage/%s", sysfsfile);
    DEBUG_PRINT(DEBUGLEV_DEVELOP, "Reading file %s", bdata(filename));
#pragma GCC diagnostic ignored "-Wnonnull"
    if (!access(bdata(filename), R_OK))
    {
        bstring content = read_file(bdata(filename));
        btrimws(content);
        struct bstrList* clist = bsplit(content, ' ');
        *valueList = clist;
        bdestroy(content);
        err = 0;
        //err = likwid_sysft_copystr(bdata(clist->entry[i]), value);
    }
    else
    {
        err = errno;
    }
    bdestroy(filename);
    return err;
}

int hugepages_sysfs_list_active(struct bstrList* valueList, int* index) {
    for (int i = 0; i < valueList->qty; i++) {
        if (bchar(valueList->entry[i], 0) == '[' && bchar(valueList->entry[i], blength(valueList->entry[i])-1) == ']') {
            *index = i;
            return 0;
        }
    }
    return -ENOENT;
}

static int hugepages_test_readable(void)
{
    int err = access("/sys/kernel/mm/transparent_hugepage/enabled", R_OK);
    if (err < 0)
    {
        return 0;
    }
    return 1;
}

static int hugepages_test_writable(void)
{
    int err = access("/sys/kernel/mm/transparent_hugepage/enabled", W_OK);
    if (err < 0)
    {
        return 0;
    }
    return 1;
}

static int hugepages_sysfs_enabled_getter(const LikwidDevice_t device, char** value) {
    struct bstrList* values = NULL;
    int err = hugepages_sysfs_list_getter(device, &values, "enabled");
    if (err < 0) {
        return err;
    }
    int active = -1;
    err = hugepages_sysfs_list_active(values, &active);
    if (err < 0) {
        bstrListDestroy(values);
        return err;
    }
    if (active < 0) {
        bstrListDestroy(values);
        return -EIO;
    }
    bdelete(values->entry[active], 0, 1);
    btrunc(values->entry[active], blength(values->entry[active]) - 1);
    err = likwid_sysft_copystr(bdata(values->entry[active]), value);
    bstrListDestroy(values);
    return err;
}

static int hugepages_sysfs_enabled_setter(const LikwidDevice_t device, const char* value) {
    struct bstrList* values = NULL;
    int err = hugepages_sysfs_list_getter(device, &values, "enabled");
    if (err < 0) {
        return err;
    }
    for (int i = 0; i < values->qty; i++) {
        if (bchar(values->entry[i], 0) == '[') {
            bdelete(values->entry[i], 0, 1);
            btrunc(values->entry[i], blength(values->entry[i]) - 1);
        }
        bstring bvalue = bfromcstr(value);
        if (bstrnicmp(bvalue, values->entry[i], blength(values->entry[i])) == BSTR_OK) {
            err = sysft_hugepages_sysfs_setter(device, value, "enabled");
            break;
        }
        bdestroy(bvalue);
    }
    bstrListDestroy(values);
    return err;
}

static int hugepages_sysfs_enabled_test(void) {
    return hugepages_test_readable();
}

static int hugepages_sysfs_shmem_getter(const LikwidDevice_t device, char** value) {
    struct bstrList* values = NULL;
    int err = hugepages_sysfs_list_getter(device, &values, "shmem_enabled");
    if (err < 0) {
        return err;
    }
    int active = -1;
    err = hugepages_sysfs_list_active(values, &active);
    if (err < 0) {
        bstrListDestroy(values);
        return err;
    }
    if (active < 0) {
        bstrListDestroy(values);
        return -EIO;
    }
    bdelete(values->entry[active], 0, 1);
    btrunc(values->entry[active], blength(values->entry[active]) - 1);
    err = likwid_sysft_copystr(bdata(values->entry[active]), value);
    bstrListDestroy(values);
    return err;
}

static int hugepages_sysfs_shmem_setter(const LikwidDevice_t device, const char* value) {
    struct bstrList* values = NULL;
    int err = hugepages_sysfs_list_getter(device, &values, "shmem_enabled");
    if (err < 0) {
        return err;
    }
    for (int i = 0; i < values->qty; i++) {
        if (bchar(values->entry[i], 0) == '[') {
            bdelete(values->entry[i], 0, 1);
            btrunc(values->entry[i], blength(values->entry[i]) - 1);
        }
        bstring bvalue = bfromcstr(value);
        if (bstrnicmp(bvalue, values->entry[i], blength(values->entry[i])) == BSTR_OK) {
            err = sysft_hugepages_sysfs_setter(device, value, "shmem_enabled");
            break;
        }
        bdestroy(bvalue);
    }
    bstrListDestroy(values);
    return err;
}

static int hugepages_sysfs_shmem_test_readable(void) {
    int err = access("/sys/kernel/mm/transparent_hugepage/shmem_enabled", R_OK);
    if (err < 0)
    {
        return 0;
    }
    return 1;
}

static int hugepages_sysfs_shmem_test_writable(void) {
    int err = access("/sys/kernel/mm/transparent_hugepage/shmem_enabled", W_OK);
    if (err < 0)
    {
        return 0;
    }
    return 1;
}

static int hugepages_sysfs_use_zero_page_getter(const LikwidDevice_t device, char** value)
{
    return sysft_hugepages_sysfs_getter(device, value, "use_zero_page");
}

static int hugepages_sysfs_use_zero_page_readable(void) {
    int err = access("/sys/kernel/mm/transparent_hugepage/use_zero_page", R_OK);
    if (err < 0)
    {
        return 0;
    }
    return 1;
}

typedef enum {
    SYSFT_HUGEPAGES_IDX_HUGE_PAGES = 0,
    SYSFT_HUGEPAGES_IDX_SHMEM,
    SYSFT_HUGEPAGES_IDX_USE_ZERO_PAGE,
} hugepages_features_index;

static _SysFeature hugepages_features[] = {
    [SYSFT_HUGEPAGES_IDX_HUGE_PAGES] = {"huge_pages", "os", "Current state of Transparent Huge Pages (THP)", hugepages_sysfs_enabled_getter, hugepages_sysfs_enabled_setter, DEVICE_TYPE_NODE, hugepages_sysfs_enabled_test, NULL},
    [SYSFT_HUGEPAGES_IDX_SHMEM] = {"shmem", "os", "Current state for Hugepages in tmpfs/shmem", hugepages_sysfs_shmem_getter, hugepages_sysfs_shmem_setter, DEVICE_TYPE_NODE, hugepages_sysfs_shmem_test_readable, NULL},
    [SYSFT_HUGEPAGES_IDX_USE_ZERO_PAGE] = {"use_zero_page", "os", "Current state of zero page usage for Transparent Huge Pages (THP)", hugepages_sysfs_use_zero_page_getter, NULL, DEVICE_TYPE_NODE, hugepages_sysfs_use_zero_page_readable, "bool"},
};

static const _SysFeatureList hugepages_feature_list = {
    .num_features = ARRAY_COUNT(hugepages_features),
    .tester = hugepages_test_readable,
    .features = hugepages_features,
};

int likwid_sysft_init_linux_hugepages(_SysFeatureList* out)
{
    if (hugepages_test_readable())
    {
        if (!hugepages_test_writable()) {
            hugepages_features[0].setter = NULL;
        }
        if (!hugepages_sysfs_shmem_test_writable()) {
            hugepages_features[1].setter = NULL;
        }
        DEBUG_PRINT(DEBUGLEV_INFO, "Register Linux Transparent Huge Pages (THP)");
        return likwid_sysft_register_features(out, &hugepages_feature_list);
    } else {
        DEBUG_PRINT(DEBUGLEV_INFO, "Failed to initialize Linux Transparent Huge Pages (THP)");
    }
    return 0;
}
