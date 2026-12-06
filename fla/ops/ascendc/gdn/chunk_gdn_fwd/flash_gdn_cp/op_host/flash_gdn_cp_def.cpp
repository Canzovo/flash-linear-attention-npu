#include "register/op_def_registry.h"

namespace ops {
class FlashGdnCp : public OpDef {
public:
    explicit FlashGdnCp(const char *name) : OpDef(name)
    {
        const auto bf16 = {ge::DT_BF16};
        const auto fp32 = {ge::DT_FLOAT};
        const auto int64 = {ge::DT_INT64};
        const auto nd = {ge::FORMAT_ND};
        this->Input("q").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("k").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("v").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("gate").ParamType(REQUIRED).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Input("beta").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("comm_context").ParamType(REQUIRED).DataType(int64).Format(nd).UnknownShapeFormat(nd);
        this->Input("local_cu_seqlens").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format(nd).UnknownShapeFormat(nd);
        this->Output("out").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Attr("pre_ranks").AttrType(REQUIRED).Int();
        this->Attr("epoch").AttrType(REQUIRED).Int();
        this->Attr("scale").AttrType(REQUIRED).Float();

        this->Attr("post_ranks").AttrType(REQUIRED).Int();

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(FlashGdnCp);
}
