/*
 * =======================================================================================
 *
 *      Filename:  sysFeatures_linux_arm.h
 *
 *      Description:  Interface to control ARM micro-arch specific settings for sysFeatures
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

#ifndef SYSFEATURES_LINUX_ARM_H
#define SYSFEATURES_LINUX_ARM_H

#include <sysFeatures_types.h>

int likwid_sysft_init_linux_arm(_SysFeatureList* out);

#endif /* SYSFEATURES_LINUX_ARM_H */
