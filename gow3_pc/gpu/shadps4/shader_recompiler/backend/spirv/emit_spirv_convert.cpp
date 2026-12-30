// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {
namespace {
Id ExtractU16(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int16) {
        return ctx.OpBitwiseAnd(ctx.U32[1], value, ctx.ConstU32(0xffffU));
    }
    return ctx.OpUConvert(ctx.U16, value);
}

Id ExtractS16(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int16) {
        return ctx.OpBitFieldSExtract(ctx.S32[1], value, ctx.u32_zero_value, ctx.ConstU32(16U));
    }
    return ctx.OpSConvert(ctx.S16, value);
}

Id ExtractU8(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int8) {
        return ctx.OpBitwiseAnd(ctx.U32[1], value, ctx.ConstU32(0xffU));
    }
    return ctx.OpUConvert(ctx.U8, value);
}

Id ExtractS8(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int8) {
        return ctx.OpBitFieldSExtract(ctx.S32[1], value, ctx.u32_zero_value, ctx.ConstU32(8U));
    }
    return ctx.OpSConvert(ctx.S8, value);
}
} // Anonymous namespace

Id EmitConvertS16F32(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int16) {
        const Id converted = ctx.OpConvertFToS(ctx.S32[1], value);
        const Id narrowed = ctx.OpBitFieldSExtract(ctx.S32[1], converted, ctx.u32_zero_value,
                                                   ctx.ConstU32(16U));
        return ctx.OpBitcast(ctx.U32[1], narrowed);
    }
    return ctx.OpSConvert(ctx.U32[1], ctx.OpConvertFToS(ctx.U16, value));
}

Id EmitConvertS16F64(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int16) {
        const Id converted = ctx.OpConvertFToS(ctx.S32[1], value);
        const Id narrowed = ctx.OpBitFieldSExtract(ctx.S32[1], converted, ctx.u32_zero_value,
                                                   ctx.ConstU32(16U));
        return ctx.OpBitcast(ctx.U32[1], narrowed);
    }
    return ctx.OpSConvert(ctx.U32[1], ctx.OpConvertFToS(ctx.U16, value));
}

Id EmitConvertS32F32(EmitContext& ctx, Id value) {
    return ctx.OpConvertFToS(ctx.U32[1], value);
}

Id EmitConvertS32F64(EmitContext& ctx, Id value) {
    return ctx.OpConvertFToS(ctx.U32[1], value);
}

Id EmitConvertS64F32(EmitContext& ctx, Id value) {
    return ctx.OpConvertFToS(ctx.U64, value);
}

Id EmitConvertS64F64(EmitContext& ctx, Id value) {
    return ctx.OpConvertFToS(ctx.U64, value);
}

Id EmitConvertU16F32(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int16) {
        return ctx.OpBitwiseAnd(ctx.U32[1], ctx.OpConvertFToU(ctx.U32[1], value),
                                ctx.ConstU32(0xffffU));
    }
    return ctx.OpUConvert(ctx.U32[1], ctx.OpConvertFToU(ctx.U16, value));
}

Id EmitConvertU16F64(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int16) {
        return ctx.OpBitwiseAnd(ctx.U32[1], ctx.OpConvertFToU(ctx.U32[1], value),
                                ctx.ConstU32(0xffffU));
    }
    return ctx.OpUConvert(ctx.U32[1], ctx.OpConvertFToU(ctx.U16, value));
}

Id EmitConvertU32F32(EmitContext& ctx, Id value) {
    return ctx.OpConvertFToU(ctx.U32[1], value);
}

Id EmitConvertU32F64(EmitContext& ctx, Id value) {
    return ctx.OpConvertFToU(ctx.U32[1], value);
}

Id EmitConvertU64F32(EmitContext& ctx, Id value) {
    return ctx.OpConvertFToU(ctx.U64, value);
}

Id EmitConvertU64F64(EmitContext& ctx, Id value) {
    return ctx.OpConvertFToU(ctx.U64, value);
}

Id EmitConvertU64U32(EmitContext& ctx, Id value) {
    return ctx.OpUConvert(ctx.U64, value);
}

Id EmitConvertU32U64(EmitContext& ctx, Id value) {
    return ctx.OpUConvert(ctx.U32[1], value);
}

Id EmitConvertF16F32(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_float16) {
        // Round to the nearest representable half, then keep that exact value in a float32
        // register. GLSL.std.450 pack/unpack do not require shaderFloat16.
        const Id pair{ctx.OpCompositeConstruct(ctx.F32[2], value, ctx.f32_zero_value)};
        const Id packed{ctx.OpPackHalf2x16(ctx.U32[1], pair)};
        const Id unpacked{ctx.OpUnpackHalf2x16(ctx.F32[2], packed)};
        return ctx.OpCompositeExtract(ctx.F32[1], unpacked, 0);
    }
    return ctx.OpFConvert(ctx.F16[1], value);
}

Id EmitConvertF32F16(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_float16) {
        // F16 values are already represented as exactly-representable float32 values.
        return value;
    }
    return ctx.OpFConvert(ctx.F32[1], value);
}

Id EmitConvertF32F64(EmitContext& ctx, Id value) {
    return ctx.OpFConvert(ctx.F32[1], value);
}

Id EmitConvertF64F32(EmitContext& ctx, Id value) {
    return ctx.OpFConvert(ctx.F64[1], value);
}

Id EmitConvertF32S8(EmitContext& ctx, Id value) {
    return ctx.OpConvertSToF(ctx.F32[1], ExtractS8(ctx, value));
}

Id EmitConvertF32S16(EmitContext& ctx, Id value) {
    return ctx.OpConvertSToF(ctx.F32[1], ExtractS16(ctx, value));
}

Id EmitConvertF32S32(EmitContext& ctx, Id value) {
    return ctx.OpConvertSToF(ctx.F32[1], value);
}

Id EmitConvertF32S64(EmitContext& ctx, Id value) {
    return ctx.OpConvertSToF(ctx.F32[1], value);
}

Id EmitConvertF32U8(EmitContext& ctx, Id value) {
    return ctx.OpConvertUToF(ctx.F32[1], ExtractU8(ctx, value));
}

Id EmitConvertF32U16(EmitContext& ctx, Id value) {
    return ctx.OpConvertUToF(ctx.F32[1], ExtractU16(ctx, value));
}

Id EmitConvertF32U32(EmitContext& ctx, Id value) {
    return ctx.OpConvertUToF(ctx.F32[1], value);
}

Id EmitConvertF32U64(EmitContext& ctx, Id value) {
    return ctx.OpConvertUToF(ctx.F32[1], value);
}

Id EmitConvertF64S8(EmitContext& ctx, Id value) {
    return ctx.OpConvertSToF(ctx.F64[1], ExtractS8(ctx, value));
}

Id EmitConvertF64S16(EmitContext& ctx, Id value) {
    return ctx.OpConvertSToF(ctx.F64[1], ExtractS16(ctx, value));
}

Id EmitConvertF64S32(EmitContext& ctx, Id value) {
    return ctx.OpConvertSToF(ctx.F64[1], value);
}

Id EmitConvertF64S64(EmitContext& ctx, Id value) {
    return ctx.OpConvertSToF(ctx.F64[1], value);
}

Id EmitConvertF64U8(EmitContext& ctx, Id value) {
    return ctx.OpConvertUToF(ctx.F64[1], ExtractU8(ctx, value));
}

Id EmitConvertF64U16(EmitContext& ctx, Id value) {
    return ctx.OpConvertUToF(ctx.F64[1], ExtractU16(ctx, value));
}

Id EmitConvertF64U32(EmitContext& ctx, Id value) {
    return ctx.OpConvertUToF(ctx.F64[1], value);
}

Id EmitConvertF64U64(EmitContext& ctx, Id value) {
    return ctx.OpConvertUToF(ctx.F64[1], value);
}

Id EmitConvertU16U32(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int16) {
        return ctx.OpBitwiseAnd(ctx.U32[1], value, ctx.ConstU32(0xffffU));
    }
    return ctx.OpUConvert(ctx.U16, value);
}

Id EmitConvertU32U16(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int16) {
        return value;
    }
    return ctx.OpUConvert(ctx.U32[1], value);
}

Id EmitConvertU8U32(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int8) {
        return ctx.OpBitwiseAnd(ctx.U32[1], value, ctx.ConstU32(0xffU));
    }
    return ctx.OpUConvert(ctx.U8, value);
}

Id EmitConvertU32U8(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int8) {
        return value;
    }
    return ctx.OpUConvert(ctx.U32[1], value);
}

Id EmitConvertS32S8(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int8) {
        return ctx.OpBitcast(ctx.U32[1],
            ctx.OpBitFieldSExtract(ctx.S32[1], value, ctx.u32_zero_value, ctx.ConstU32(8U)));
    }
    return ctx.OpSConvert(ctx.U32[1], value);
}

Id EmitConvertS32S16(EmitContext& ctx, Id value) {
    if (!ctx.profile.support_int16) {
        return ctx.OpBitcast(ctx.U32[1],
            ctx.OpBitFieldSExtract(ctx.S32[1], value, ctx.u32_zero_value, ctx.ConstU32(16U)));
    }
    return ctx.OpSConvert(ctx.U32[1], value);
}

} // namespace Shader::Backend::SPIRV
