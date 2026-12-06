/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the repository.
 */

// Shared chunk32 coefficients for E and M. Each AIV owns the same 64 K rows
// in both FP32 states. The corresponding BF16 images feed the original W@H.
__aicore__ inline void ProcessAffine()
{
    static_assert(kFastInfer, "The dense affine path uses [K,V] states.");
    if ASCEND_IS_AIV {
        ProcessAffineAiv();
    }
    if ASCEND_IS_AIC {
        ProcessAffineAic();
    }
}

private:
    // These flags have no producer in the summary's forward-output-free path.
    static constexpr uint16_t kFlagAffineMP = kFlagO;
    static constexpr uint16_t kFlagAffineMV = kFlagQ;
    static constexpr uint16_t kFlagAffineMD = kFlagAttn;
    static constexpr uint16_t kFlagAffineEReady = kFlagH0;
    static constexpr uint16_t kFlagAffineMReady = kFlagOd;

    static constexpr uint32_t kAffineRows = 64;
    static constexpr uint32_t kAffineHalf = kAffineRows * kDim;
    static constexpr uint32_t kAffineImage = kUbQ;
    static constexpr uint32_t kAffineState = kUbO;
    static constexpr uint32_t kAffineAux = kAffineState + kAffineHalf * sizeof(float);
    static constexpr uint32_t kAffineL1M = 176 * 1024;

    __aicore__ inline void InitAffineState(LocalTensor<float> matrix, LocalTensor<bfloat16_t> matrixImage,
                                          LocalTensor<bfloat16_t> l1Matrix)
    {
        Duplicate(ubState_, static_cast<bfloat16_t>(0), kAffineHalf);
        Duplicate(ubStateF_, 0.0f, kAffineHalf);
        Duplicate(ubNdF_, 0.0f, kAffineHalf);

        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        for (uint32_t row = 0; row < kAffineRows; ++row) {
            ubNdF_.SetValue(row * kDim + sub_ * kAffineRows + row, 1.0f);
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        NdFp32ToPanels(matrix, ubNdF_);
        PipeBarrier<PIPE_V>();
        Cast(matrixImage, matrix, RoundMode::CAST_RINT, kAffineHalf);

        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        CopyStatePanelsTo(l1H_, ubState_, 0, kDim / 16);
        CopyStatePanelsTo(l1Matrix, matrixImage, 0, kDim / 16);
        PipeBarrier<PIPE_MTE3>();
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagH);
    }

    __aicore__ inline void PrepareAffineInputs()
    {
        PublishK();
        ScaleRowsVF(ubV_, ubBe_, reinterpret_cast<__ubuf__ bfloat16_t *>(ubVnz_.GetPhyAddr()));
    }

    __aicore__ inline void PublishAffineInputs(uint32_t chunk)
    {
        PublishKFlag(chunk);
        const uint32_t slot = AivOf(chunk);
        CopyPaddedNz32ToL1(l1Vb_[slot], ubVnz_);
        CopyPaddedNz32ToL1(l1Kbg_[slot], ubKbg_);
        SetFlag<HardEvent::MTE3_V>(3);
        nzArmed_ = 1;
    }

    __aicore__ inline void SolveAffine(uint32_t chunk)
    {
        const bool useDiff = EgUseDiff(ubEg_);
        CrossCoreWaitFlag<0x4, PIPE_V>(kFlagKkt);
        GateAttnVF<1>(ubEg_, ubBe_, ubKkt_, ubQk_, ubL_, ubAttn_, useDiff);
        InvertAVF(ubL_, ubA_, ubAbf_, ubEye_);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNdToL1(l1A_[AivOf(chunk)], ubAbf_, kBt, kBt);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagInv);
    }

    template <uint16_t kResidualFlag, uint16_t kValueFlag>
    __aicore__ inline void EmitAffineV(LocalTensor<bfloat16_t> residual, LocalTensor<bfloat16_t> value,
                                     LocalTensor<bfloat16_t> l1Value, LocalTensor<float> eg, bool useDiff)
    {
        CrossCoreWaitFlag<0x4, PIPE_V>(kResidualFlag);
        const uint32_t row0 = sub_ * 16;
        VnewHalfVF<false>(residual, eg, value, value, row0, 0, 16, useDiff);
        SetFlag<HardEvent::V_MTE3>(4);
        WaitFlag<HardEvent::V_MTE3>(4);
        CopyHalfNz(l1Value, value, row0);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kValueFlag);
    }

    template <uint16_t kDeltaFlag>
    __aicore__ inline void UpdateAffineState(LocalTensor<float> state, LocalTensor<bfloat16_t> image,
                                            LocalTensor<bfloat16_t> l1State, float decay, bool upload)
    {
        CrossCoreWaitFlag<0x4, PIPE_V>(kDeltaFlag);
        // The previous BF16 state is already in L1. Reuse its UB range for
        // D, then replace each D panel with the newly rounded state.
        SaxpyStateVF(state, image, image, decay);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        if (upload) {
            CopyStatePanelsTo(l1State, image, 0, kDim / 16);
        }
    }

    __aicore__ inline void StoreAffineState(LocalTensor<float> state, uint64_t offset)
    {
        PanelsFp32ToNd(ubNdF_, state);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        DataCopy(stateFGm_[offset], ubNdF_, kAffineHalf);
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
    }

    __aicore__ inline void ProcessAffineAiv()
    {
        if (!hasWork_) {
            return;
        }
        // Q, q_exp, attention and o are dead in this path. Reuse their UB
        // for the second state, and move K and the solve/cumsum scratch.
        ubK_ = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kUbQexp);
        ubG2_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbQnz);
        ubEg2_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kUbQnz + 1024);
        ubEye_ = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kAffineAux);
        ubSh_ = buf.template GetBuffer<BufferType::ASCEND_UB, uint32_t>(kAffineAux + 4096);
        auto matrix = buf.template GetBuffer<BufferType::ASCEND_UB, float>(kAffineState);
        auto matrixImage = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kAffineImage);
        auto l1Matrix = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kAffineL1M);
        GenAuxMatrixVF(ubSh_, ubEye_);

        for (uint32_t head = blockIdx_; head < totalHeads_; head += aicNum_) {
            GetCurIdx(head);
            InitAffineState(matrix, matrixImage, l1Matrix);
            if (sub_ < nChunk_) {
                PrepareLoad<true>(sub_);
                PrepareAffineInputs();
                PublishAffineInputs(sub_);
                SolveAffine(sub_);
            }
            for (uint32_t chunk = 0; chunk < nChunk_; ++chunk) {
                const bool owner = AivOf(chunk) == sub_;
                const uint32_t nextOwnChunk = chunk + 2;
                const bool prefetch = owner && nextOwnChunk < nChunk_;
                if (!owner) {
                    LoadGate(chunk);
                }
                if (prefetch) {
                    PrepareLoad<true>(nextOwnChunk);
                }

                auto eg = owner ? ubEg_ : ubEg2_;
                bool useDiff = false;
                const float decay = DecayOf(eg, useDiff);
                const bool upload = chunk + 1 < nChunk_;
                EmitAffineV<kFlagP, kFlagV>(ubU_, ubVg_, l1Vg_, eg, useDiff);
                EmitAffineV<kFlagAffineMP, kFlagAffineMV>(ubQk_.template ReinterpretCast<bfloat16_t>(),
                                                         ubVn_, l1Vn_, eg, useDiff);
                // Both residual readers have released the current gate. Run
                // the next preparation or solve while Cube computes D.
                if (prefetch) {
                    PrepareAffineInputs();
                } else if (!owner && chunk > 0 && chunk + 1 < nChunk_) {
                    SolveAffine(chunk + 1);
                }
                UpdateAffineState<kFlagD>(ubStateF_, ubState_, l1H_, decay, upload);
                if (upload) {
                    CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagAffineEReady + sub_ * kAiv1);
                }
                UpdateAffineState<kFlagAffineMD>(matrix, matrixImage, l1Matrix, decay, upload);
                if (upload) {
                    CrossCoreSetFlag<0x4, PIPE_MTE3>(kFlagAffineMReady + sub_ * kAiv1);
                }
                if (prefetch) {
                    // The second D has now finished consuming L1 K in this slot.
                    PublishAffineInputs(nextOwnChunk);
                }
            }

            if (nzArmed_ != 0) {
                WaitFlag<HardEvent::MTE3_V>(3);
                nzArmed_ = 0;
            }
            const uint64_t start = static_cast<uint64_t>(head) * 2 * kDim * kDim + sub_ * kAffineHalf;
            StoreAffineState(ubStateF_, start);
            StoreAffineState(matrix, start + kDim * kDim);
        }
    }

    __aicore__ inline void AffineD(uint32_t slot, LocalTensor<bfloat16_t> l1Value,
                                   LocalTensor<bfloat16_t> delta, uint16_t readyFlag)
    {
        constexpr uint32_t kHalfKStride = 4 * kBt * 16;
        for (uint8_t sub = 0; sub < 2; ++sub) {
            WaitFlag<HardEvent::M_MTE1>(1);
            if (sub == 0) {
                LoadL1ToL0AB(l1K_[slot], l1Value, l0A_[1], l0B_[1], kAffineRows, kDim, kBt, true, true);
            } else {
                // Same residual for both K panels. M_MTE1 protects the
                // L0A overwrite, while L0B remains resident until both MADs.
                constexpr uint16_t kTokenFracs = kBt / 16;
                constexpr uint16_t kRowFracs = kAffineRows / 16;
                LoadData(l0A_[1], l1K_[slot][kHalfKStride], LoadData2DParamsV2{
                    0, 0, kTokenFracs, kRowFracs, kTokenFracs, kRowFracs, true, 0});
            }
            SetFlag<HardEvent::MTE1_M>(1);
            WaitFlag<HardEvent::MTE1_M>(1);
            WaitFlag<HardEvent::FIX_M>(1);
            MmadL0ToL0C(l0A_[1], l0B_[1], l0C1_, kAffineRows, kDim, kBt, true);
            SetFlag<HardEvent::M_MTE1>(1);
            SetFlag<HardEvent::M_FIX>(1);
            WaitFlag<HardEvent::M_FIX>(1);
            FixpipeBf16UbNz(delta, l0C1_, kAffineRows, kDim, sub);
            SetFlag<HardEvent::FIX_M>(1);
            PipeBarrier<PIPE_FIX>();
            CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(readyFlag + sub * kAiv1));
        }
    }

    template <uint16_t kFlag>
    __aicore__ inline void WaitForBothAivs()
    {
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kFlag);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlag + kAiv1));
    }

    __aicore__ inline void ProcessAffineAic()
    {
        if (!hasWork_) {
            return;
        }
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        auto l1Matrix = buf.template GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kAffineL1M);
        auto l1Entry = l1H_;
        auto matrixImage = buf.template GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kAffineImage);
        for (uint32_t head = blockIdx_; head < totalHeads_; head += aicNum_) {
            WaitForBothAivs<kFlagH>();
            for (uint32_t chunk = 0; chunk < nChunk_ && chunk < 2; ++chunk) {
                Kkt(chunk, static_cast<uint8_t>(chunk));
            }
            for (uint32_t chunk = 0; chunk < nChunk_; ++chunk) {
                const uint32_t slot = AivOf(chunk);
                CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kFlagInv + slot * kAiv1));
                // U and W depend on this chunk's prepared tiles only.
                MatmulAvAndKbgLoadW(slot);
                if (chunk > 0) {
                    WaitForBothAivs<kFlagAffineEReady>();
                }
                MatmulWHCols0To63();
                WaitFlag<HardEvent::M_MTE1>(1);
                MatmulWHCols64To127Write(false, ubU_, kFlagP);

                // P.E and P.M use separate UB destinations. Both project the
                // same W in L0A bank 0 before either state update is issued.
                WaitFlag<HardEvent::M_MTE1>(0);
                SetFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::FIX_M>(0);
                if (chunk > 0) {
                    WaitForBothAivs<kFlagAffineMReady>();
                }
                l1H_ = l1Matrix;
                MatmulWHCols0To63(true);
                WaitFlag<HardEvent::M_MTE1>(1);
                MatmulWHCols64To127Write(true, ubQk_.template ReinterpretCast<bfloat16_t>(), kFlagAffineMP);
                l1H_ = l1Entry;

                if (chunk > 0 && chunk + 1 < nChunk_) {
                    // W has had both consumers. Reuse bank 0 for the next Gram.
                    Kkt(chunk + 1, 0);
                }
                WaitForBothAivs<kFlagV>();
                AffineD(slot, l1Vg_, ubState_, kFlagD);
                WaitForBothAivs<kFlagAffineMV>();
                AffineD(slot, l1Vn_, matrixImage, kFlagAffineMD);
            }
        }
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(1);
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
    }

public:
