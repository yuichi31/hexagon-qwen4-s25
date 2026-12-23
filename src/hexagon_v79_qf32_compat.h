#ifndef HEXAGON_V79_QF32_COMPAT_H
#define HEXAGON_V79_QF32_COMPAT_H
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#undef Q6_Vsf_vadd_VsfVsf
#define Q6_Vsf_vadd_VsfVsf(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf((a), (b)))
#undef Q6_Vsf_vsub_VsfVsf
#define Q6_Vsf_vsub_VsfVsf(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf((a), (b)))
#undef Q6_Vsf_vmpy_VsfVsf
#define Q6_Vsf_vmpy_VsfVsf(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf((a), (b)))
#undef Q6_Vsf_vabs_Vsf
#define Q6_Vsf_vabs_Vsf(a) Q6_V_vand_VV((a), Q6_V_vsplat_R(0x7fffffff))
#endif
