"""NORM-FP4-01: one gamma sign change with fused row and unfused controls."""

import torch

from rocm_kernel_verifier.measured import compare_measured_pair


def decode(data, scale, device):
    if (data.shape != (256, 128) or scale.shape != (256, 8) or data.dtype != torch.float4_e2m1fn_x2 or
            scale.dtype != torch.float8_e8m0fnu or data.device != device or scale.device != device):
        raise ValueError("unexpected FP4/scale ABI")
    b = data.cpu().contiguous().view(torch.uint8)
    codes = torch.stack((b & 15, b >> 4), -1).reshape(256, 256)
    scales = scale.cpu().contiguous().view(torch.uint8)
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    values = lut[(codes & 7).long()] * torch.where(codes >= 8, -1, 1)
    return values * torch.exp2(scales.float() - 127).repeat_interleave(32, 1), scales


def run():
    from primus_turbo.pytorch.core.low_precision import Float4QuantConfig, ScalingGranularity, ScalingRecipe
    from primus_turbo.pytorch.ops.normalization import rmsnorm_residual_fp4
    from primus_turbo.pytorch.ops.quantization import quantize_fp4_with_trans

    details = {}
    controls = True
    for fused in (False, True):
        rows, cols, scales, gold_rows, gold_cols = [], [], [], [], []
        for sign in (1, -1):
            x = torch.full((256, 256), .75, dtype=torch.bfloat16, device="cuda")
            r = torch.full_like(x, .25)
            gamma = x.new_ones(256)
            gamma[32] = sign
            # x+r=rstd=1; 16-point normalized Walsh of a constant has only DC.
            y = gamma[None, :].expand_as(x).contiguous()
            row = y.cpu().float()
            col = torch.zeros_like(row)
            col[:, ::16] = (4 * row[0])[:, None]
            gold_rows.append(row)
            gold_cols.append(col)
            if fused:
                _, residual, pair = rmsnorm_residual_fp4(x, r, gamma, eps=0., config=Float4QuantConfig(scale_rounding_mode=0), skip_y_store=True)
                if residual.dtype != x.dtype or residual.shape != x.shape or residual.device != x.device:
                    raise ValueError("unexpected residual ABI")
                controls &= bool((residual == 1).all())
                data, scale = pair.data.qdata, pair.data.scale_inv
                data_t, scale_t = pair.data_t.qdata, pair.data_t.scale_inv
            else:
                data, scale, data_t, scale_t = quantize_fp4_with_trans(
                    y, torch.float4_e2m1fn_x2, ScalingGranularity.MX_BLOCKWISE, block_size=32,
                    scaling_recipe=ScalingRecipe(), scaling_recipe_for_trans=ScalingRecipe(use_rht=True), scale_rounding_mode=0)
            rows.append(decode(data, scale, x.device)[0])
            decoded, sc = decode(data_t, scale_t, x.device)
            cols.append(decoded)
            scales.append(int(sc[32, 0]))
        row_report = compare_measured_pair(*rows, *gold_rows)
        col_report = compare_measured_pair(*cols, *gold_cols)
        details["fused" if fused else "unfused"] = dict(row=row_report, column=col_report, dc_scale=scales,
                                                         dc=[float(c[32, 0]) for c in cols])
        controls &= row_report["status"] == "pass" and scales == [127, 127]
        if not fused:
            controls &= col_report["status"] == "pass"
    signature = col_report["errors"] == dict(base=0, probe=16, delta=16) and torch.equal(cols[0], cols[1])
    return controls, col_report["status"] == "pass", signature, details
