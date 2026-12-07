/*
 * =======================================================================================
 *
 *      Filename:  sysFeatures_linux_arm.c
 *
 *      Description:  Interface to read ARM specific info from Linux for sysFeatures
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
#include <sysFeatures_linux_arm.h>
#include <bstrlib.h>
#include <bstrlib_helper.h>
#include <types.h>

static int sysft_linux_arm_sve_vlen_getter(const LikwidDevice_t device, char** value)
{
    int err = 0;
    if ((!device) || (!value) || (device->type != DEVICE_TYPE_NODE))
    {
        return -EINVAL;
    }
    bstring content = read_file("/proc/sys/abi/sve_default_vector_length");
    btrimws(content);
    uint64_t vlen_bytes = 0;
    err = likwid_sysft_string_to_uint64(bdata(content), &vlen_bytes);
    bdestroy(content);
    if (err < 0) {
        return err;
    }
    return likwid_sysft_uint64_to_string(vlen_bytes * 8, value);
}

static int sysft_linux_arm_sve_test(void) {
    int err = access("/proc/sys/abi/sve_default_vector_length", F_OK);
    if (err < 0)
    {
        return 0;
    }
    return 1;
}

static _SysFeature sysft_linux_arm_sve_features[] = {
    {"sve_vector_length", "os", "Vector length of SVE registers", sysft_linux_arm_sve_vlen_getter, NULL, DEVICE_TYPE_NODE, sysft_linux_arm_sve_test, "bit"},
};

static const _SysFeatureList sysft_linux_arm_sve_feature_list = {
    .num_features = ARRAY_COUNT(sysft_linux_arm_sve_features),
    .tester = NULL,
    .features = sysft_linux_arm_sve_features,
};

int likwid_sysft_init_linux_arm(_SysFeatureList* out)
{
    if (sysft_linux_arm_sve_test())
    {
        DEBUG_PRINT(DEBUGLEV_INFO, "Register SVE vector length");
        return likwid_sysft_register_features(out, &sysft_linux_arm_sve_feature_list);
    }
    return 0;
}
