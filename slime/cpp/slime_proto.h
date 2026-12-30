#ifndef SLIME_PROTO_H
#define SLIME_PROTO_H

#include <stddef.h>
#include <stdint.h>

#define SLIME_WIRE_VERSION 1
#define SLIME_MAX_FRAME_BYTES (64u * 1024u * 1024u)

#define SLIME_MAGIC_SL01 "SL01"
#define SLIME_MAGIC_SL02 "SL02"
#define SLIME_MAGIC_SLR1 "SLR1"
#define SLIME_MAGIC_PH01 "PH01"
#define SLIME_MAGIC_PHR1 "PHR1"
#define SLIME_MAGIC_PH02 "PH02"
#define SLIME_MAGIC_PHR2 "PHR2"
#define SLIME_MAGIC_SLT1 "SLT1"

#ifdef __cplusplus
namespace slime::proto {

// Wire framing & protocol constants (shared across C++, CUDA, and server).
inline constexpr uint32_t kWireVersion = SLIME_WIRE_VERSION;
inline constexpr uint32_t kMaxFrameBytes = SLIME_MAX_FRAME_BYTES;

inline constexpr char kMagicSL01[4] = {'S', 'L', '0', '1'};
inline constexpr char kMagicSL02[4] = {'S', 'L', '0', '2'};
inline constexpr char kMagicSLR1[4] = {'S', 'L', 'R', '1'};
inline constexpr char kMagicPH01[4] = {'P', 'H', '0', '1'};
inline constexpr char kMagicPHR1[4] = {'P', 'H', 'R', '1'};
inline constexpr char kMagicPH02[4] = {'P', 'H', '0', '2'};
inline constexpr char kMagicPHR2[4] = {'P', 'H', 'R', '2'};
inline constexpr char kMagicSLT1[4] = {'S', 'L', 'T', '1'};

// Geometry & solver safety / DoS bounds.
inline constexpr int64_t kMaxCoordNm = 1'000'000'000'000LL; // 1 km in nm
inline constexpr int64_t kMaxGapNm = 1'000'000'000LL;       // 1 m in nm
inline constexpr int kMaxNumThreads = 64;
inline constexpr size_t kMaxSeeds = 32;
inline constexpr int kMaxPathfinderIters = 200;
inline constexpr int kMaxOtIters = 500;
inline constexpr double kMaxAlnsBudgetMs = 600'000.0;       // 10 min
inline constexpr size_t kMaxParts = 4096;
inline constexpr size_t kMaxNuclei = 64;
inline constexpr size_t kMaxDecapHints = 4096;
inline constexpr size_t kMaxPinRoleHints = 32768;
inline constexpr size_t kMaxEsdHints = 1024;
// Dense matrix allocation caps for circuit-web affinity (n * m) and harmonic diffusion (nt * (nt + m)).
inline constexpr size_t kMaxAffinityElements = 262'144u;            // 2 MiB of doubles
inline constexpr size_t kMaxDiffusionElements = 4u * 1024u * 1024u; // 32 MiB of doubles

// Physarum 2-layer multi-commodity solver constants (matching slime/route/physarum.py).
inline constexpr float kDiagLenFactor = 1.41421356f * 1.06f;
inline constexpr float kEdgeCap = 0.75f;
inline constexpr float kViaCap = 0.55f;
inline constexpr float kViaResistGate = 2.5f;
inline constexpr float kPinEps = 1e-5f;
inline constexpr float kConductanceMin = 1e-3f;
inline constexpr float kConductanceMax = 6.0f;
inline constexpr float kSatK = 0.55f;
inline constexpr float kNormPctTotal = 0.985f;
inline constexpr float kNormPctNet = 0.990f;

// Physarum PH01/PH02 dimension / memory amplification caps & L-layer constants.
inline constexpr uint32_t kMaxGridDim = 512u;
inline constexpr uint32_t kMaxCommodities = 512u;
inline constexpr uint32_t kMaxIters = 200u;
inline constexpr uint32_t kMaxLayers = 16u;
inline constexpr uint32_t kMaxViaTypes = 8u;
// Cap K * M float elements at 16M (64 MiB per K*M array, ~384 MiB across 6 device buffers).
inline constexpr size_t kMaxPhysarumElements = 16u * 1024u * 1024u;

inline constexpr uint32_t kLayerSigAny = 0u;
inline constexpr uint32_t kLayerSigH = 1u;
inline constexpr uint32_t kLayerSigV = 2u;
inline constexpr uint32_t kLayerPlaneDedicated = 3u;
inline constexpr uint32_t kLayerPlaneMixed = 4u;

inline constexpr uint32_t kViaKindThrough = 0u;
inline constexpr uint32_t kViaKindBlind = 1u;
inline constexpr uint32_t kViaKindBuried = 2u;
inline constexpr uint32_t kViaKindMicrovia = 3u;

inline constexpr uint32_t kPh02FlagFp16Bbox = 1u;
inline constexpr float kPlaneCutAlpha = 0.35f;
inline constexpr float kViaLatCoupling = 0.25f;
inline constexpr float kLatViaCoupling = 0.50f;
inline constexpr float kMicroviaStackPenalty = 1.0f;
inline constexpr float kFp16BboxEps = 1e-4f;

} // namespace slime::proto
#endif

#endif // SLIME_PROTO_H
