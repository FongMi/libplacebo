#include "gpu_tests.h"
#include "gpu.h"

#include <libplacebo/dummy.h>
#include <libplacebo/renderer.h>

struct sampler_probe {
    bool coupled;
    int reads, binding;
};

static bool prefer_linear(pl_tex tex)
{
    const struct sampler_probe *probe = tex->params.user_data;
    return probe && probe->coupled;
}

static pl_pass create_pass(pl_gpu gpu, const struct pl_pass_params *params)
{
    struct pl_pass_t *pass = pl_alloc_ptr(NULL, pass);
    pass->params = pl_pass_params_copy(pass, params);
    return pass;
}

static void destroy_pass(pl_gpu gpu, pl_pass pass)
{
    pl_free((void *) pass);
}

static void check_bindings(pl_gpu gpu, const struct pl_pass_run_params *run)
{
    const struct pl_pass_params *params = &run->pass->params;
    for (int i = 0; i < params->num_descriptors; i++) {
        const struct pl_desc *desc = &params->descriptors[i];
        if (desc->type != PL_DESC_SAMPLED_TEX)
            continue;
        const struct pl_desc_binding *binding = &run->desc_bindings[i];
        pl_tex tex = binding->object;
        REQUIRE_CMP(desc->sampler_signature, ==, tex->sampler_signature, PRIu64);
        if (!tex->sampler_signature) {
            REQUIRE_CMP(binding->sample_mode, ==, PL_TEX_SAMPLE_NEAREST, "d");
            continue;
        }

        struct sampler_probe *probe = tex->params.user_data;
        enum pl_tex_sample_mode mode = probe->coupled ? PL_TEX_SAMPLE_LINEAR
                                                     : PL_TEX_SAMPLE_NEAREST;
        REQUIRE_CMP(binding->sample_mode, ==, mode, "d");
        REQUIRE_CMP(desc->sample_mode, ==, mode, "d");
        REQUIRE_CMP(desc->binding, >=, params->num_descriptors, "d");
        if (probe->reads)
            REQUIRE_CMP(desc->binding, ==, probe->binding, "d");
        probe->binding = desc->binding;
        probe->reads++;
    }
}

static void test_immutable_samplers(pl_gpu gpu, pl_tex tex)
{
    struct pl_gpu_fns *fns = PL_PRIV(gpu);
    struct pl_gpu_fns saved = *fns;
    fns->tex_prefer_linear = prefer_linear;
    fns->pass_create = create_pass;
    fns->pass_run = check_bindings;
    fns->pass_destroy = destroy_pass;

    pl_renderer rr = pl_renderer_create(gpu->log, gpu);
    struct pl_frame src = {
        .repr = pl_color_repr_hdtv, .color = pl_color_space_bt709,
        .num_planes = 2, .planes = {
            {.components = 1, .component_mapping = {PL_CHANNEL_Y}},
            {.components = 2, .component_mapping = {PL_CHANNEL_CB, PL_CHANNEL_CR}},
        },
    };
    pl_tex out = pl_tex_create(gpu, pl_tex_params(
        .w = tex->params.w, .h = tex->params.h,
        .format = tex->params.format, .renderable = true));
    REQUIRE(out);
    struct pl_frame dst = {
        .repr = pl_color_repr_rgb, .color = pl_color_space_bt709,
        .num_planes = 1, .planes = {{.texture = out, .components = 3,
                                     .component_mapping = {0, 1, 2}}},
    };

    // Swap the immutable sampler between planes without changing the shader
    // operations. Its binding must stay fixed while the input order changes.
    for (int coupled = 0; coupled <= 1; coupled++) {
        struct sampler_probe probe = {.coupled = coupled};
        struct pl_tex_t immutable = *tex;
        immutable.sampler_signature = 1 + coupled;
        immutable.params.user_data = &probe;
        for (int i = 0; i < 2; i++) {
            src.planes[i].texture = &immutable;
            src.planes[1 - i].texture = tex;
            REQUIRE(pl_render_image(rr, &src, &dst, &pl_render_fast_params));
            REQUIRE_CMP(probe.reads, ==, i + 1, "d");
        }
    }
    pl_tex_destroy(gpu, &out);
    pl_renderer_destroy(&rr);
    *fns = saved;
}

int main()
{
    pl_log log = pl_test_logger();
    pl_gpu gpu = pl_gpu_dummy_create(log, NULL);
    pl_buffer_tests(gpu);
    pl_texture_tests(gpu);

    pl_tex dummy = pl_tex_dummy_create(gpu, pl_tex_dummy_params(
        .w = 100,
        .h = 100,
        .format = pl_find_named_fmt(gpu, "rgba8"),
    ));
    test_immutable_samplers(gpu, dummy);

    // Attempt creating a shader and accessing the resulting LUT
    struct pl_sample_src src = {
        .tex = dummy,
        .new_w = 1000,
        .new_h = 1000,
    };

    pl_shader_obj lut = NULL;
    struct pl_sample_filter_params filter_params = {
        .filter = pl_filter_ewa_lanczos,
        .lut = &lut,
    };

    pl_shader sh = pl_shader_alloc(log, pl_shader_params( .gpu = gpu ));
    REQUIRE(pl_shader_sample_polar(sh, &src, &filter_params));
    const struct pl_shader_res *res = pl_shader_finalize(sh);
    REQUIRE(res);

    for (int n = 0; n < res->num_descriptors; n++) {
        const struct pl_shader_desc *sd = &res->descriptors[n];
        if (sd->desc.type != PL_DESC_SAMPLED_TEX)
            continue;

        pl_tex tex = sd->binding.object;
        const float *data = (float *) pl_tex_dummy_data(tex);
        if (!data)
            continue; // means this was the `dummy` texture

#ifdef PRINT_LUTS
        for (int i = 0; i < tex->params.w; i++)
            printf("lut[%d] = %f\n", i, data[i]);
#endif
    }

    // Try out generation of the sampler2D interface
    src.tex = NULL;
    src.tex_w = 100;
    src.tex_h = 100;
    src.format = PL_FMT_UNORM;
    src.sampler = PL_SAMPLER_NORMAL;
    src.mode = PL_TEX_SAMPLE_LINEAR;

    pl_shader_reset(sh, pl_shader_params( .gpu = gpu ));
    REQUIRE(pl_shader_sample_polar(sh, &src, &filter_params));
    REQUIRE((res = pl_shader_finalize(sh)));
    REQUIRE_CMP(res->input, ==, PL_SHADER_SIG_SAMPLER, "u");

    pl_shader_free(&sh);
    pl_shader_obj_destroy(&lut);
    pl_tex_destroy(gpu, &dummy);
    pl_gpu_dummy_destroy(&gpu);
    pl_log_destroy(&log);
}
