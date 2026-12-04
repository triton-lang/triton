#pragma once

#include "Compat.h"

namespace gsan {

// Decoded tensor descriptors share one traversal in GSanLibrary.cu. Each
// decoder exposes the global tensor geometry (base, shape, byteStride) and the
// target's interpretation of instruction operands that differ in signedness:
//   enabled():  whether the descriptor transfers anything.
//   rowIndex(): how a gather/scatter row index is interpreted.
struct TensorDescInfo {
  // Raw format tags in descriptor word 2, bits [10:7]. The CUDA tensor map
  // API uses a different encoding for these formats.
  enum class ElementType : uint32_t { B4x16P64 = 12, B6x16P32 = 13 };

  static constexpr int kShapeWordBase = 8;
  static constexpr int kStrideWordBase = 3;
  static constexpr int kStrideUnitBytes = 16;

  uintptr_t base;
  const uint32_t *words;
  int rank;
  int bytesPerElem;

  GSAN_DEVICE bool enabled() const { return true; }
  GSAN_DEVICE ElementType elementType() const {
    return static_cast<ElementType>((words[2] >> 7) & 0xf);
  }

  GSAN_DEVICE int64_t shape(int dim) const {
    return static_cast<int64_t>(words[kShapeWordBase + rank - 1 - dim]) + 1;
  }

  GSAN_DEVICE uintptr_t byteStride(int dim) const {
    if (dim + 1 == rank)
      return bytesPerElem;
    int index = rank - 2 - dim;
    uintptr_t low = words[kStrideWordBase + index];
    uintptr_t high = (words[7] >> (4 * index)) & 0xf;
    return (low | (high << 32)) * kStrideUnitBytes;
  }

  // TMA row indices are signed; negative rows are clipped.
  GSAN_DEVICE int64_t rowIndex(int index) const { return index; }
  GSAN_DEVICE int elementStride(int dim) const {
    return ((words[13] >> (3 * (rank - 1 - dim))) & 7) + 1;
  }

  GSAN_DEVICE int im2colCorner(int dim, bool upper) const {
    // Word 14 packs the W/H/D lower corners in its low half and the upper
    // corners in its high half. Each signed field has 16/8/5 bits at rank
    // 3/4/5.
    int bits = rank == 3 ? 16 : rank == 4 ? 8 : 5;
    int shift = bits * (rank - 2 - dim) + (upper ? 16 : 0);
    int field = (words[14] >> shift) & ((1u << bits) - 1);
    int sign = 1 << (bits - 1);
    return (field ^ sign) - sign;
  }
};

// The native AMD descriptor ABI is flat {i32 x 12/20}, with tensor
// dimensions in elements and non-inner strides in 48-bit element units.
// Tile dimensions and LDS padding describe physical instruction distribution;
// the checker receives the logical tile shape separately.
struct TDMDescInfo {
  uintptr_t base;
  const uint32_t *words;
  int rank;
  int bytesPerElem;

  GSAN_DEVICE bool enabled() const { return (words[0] & 3) != 0; }

  GSAN_DEVICE int64_t shape(int dim) const {
    switch (rank - 1 - dim) {
    case 0:
      return static_cast<uint32_t>((words[5] >> 16) | (words[6] << 16));
    case 1:
      return static_cast<uint32_t>((words[6] >> 16) | (words[7] << 16));
    case 2:
      return words[12];
    case 3:
      return words[13];
    default:
      return static_cast<uint32_t>((words[17] >> 16) | (words[18] << 16));
    }
  }

  GSAN_DEVICE uintptr_t byteStride(int dim) const {
    uintptr_t stride;
    switch (rank - 1 - dim) {
    case 0:
      stride = 1;
      break;
    case 1:
      stride = words[9] | (static_cast<uintptr_t>(words[10] & 0xFFFF) << 32);
      break;
    case 2:
      stride = (words[10] >> 16) | (static_cast<uintptr_t>(words[11]) << 16);
      break;
    case 3:
      stride = words[14] | (static_cast<uintptr_t>(words[15] & 0xFFFF) << 32);
      break;
    default:
      stride = words[16] | (static_cast<uintptr_t>(words[17] & 0xFFFF) << 32);
      break;
    }
    return stride * bytesPerElem;
  }

  // TDM row indices and bounds are unsigned 32-bit descriptor fields.
  GSAN_DEVICE int64_t rowIndex(int index) const {
    return static_cast<uint32_t>(index);
  }
};

inline GSAN_DEVICE TDMDescInfo decodeTDMDesc(const void *descriptor, int rank,
                                             int bytesPerElem) {
  auto *words = reinterpret_cast<const uint32_t *>(descriptor);
  uintptr_t base =
      words[2] | (static_cast<uintptr_t>(words[3] & 0x7FFFFFFF) << 32);
  return {base, words, rank, bytesPerElem};
}

#if defined(__AMDGCN__)
inline GSAN_DEVICE TDMDescInfo decodeTensorDesc(const void *descriptor,
                                                int rank, int bytesPerElem) {
  return decodeTDMDesc(descriptor, rank, bytesPerElem);
}
#else
inline GSAN_DEVICE TensorDescInfo decodeTensorDesc(const void *descriptor,
                                                   int rank, int bytesPerElem) {
  return {*reinterpret_cast<const uintptr_t *>(descriptor),
          reinterpret_cast<const uint32_t *>(descriptor), rank, bytesPerElem};
}

template <typename RowHandler>
GSAN_DEVICE void forEachIm2ColRow(const void *descriptor, const int *coords,
                                  int rank, const int16_t *blockShape,
                                  const int16_t *offsets, int bytesPerElem,
                                  int warpId, int numWarps,
                                  RowHandler &handleRow) {
  TensorDescInfo desc = decodeTensorDesc(descriptor, rank, bytesPerElem);
  int channelDim = rank - 1;
  int64_t channels = desc.shape(channelDim);
  auto elementType = desc.elementType();
  // FP4-padded descriptors count individual nibbles. Triton's i8 descriptor
  // coordinates and block shape count packed bytes in global memory.
  if (elementType == TensorDescInfo::ElementType::B4x16P64)
    channels /= 2;
  // FP6 coordinates count logical six-bit values packed into global bytes.
  int channelBits = elementType == TensorDescInfo::ElementType::B6x16P32
                        ? 6
                        : bytesPerElem * 8;
  int64_t firstChannel = coords[channelDim] > 0 ? coords[channelDim] : 0;
  int64_t endChannel = static_cast<int64_t>(coords[channelDim]) + blockShape[1];
  endChannel = endChannel < channels ? endChannel : channels;
  if (endChannel <= firstChannel)
    return;

  int64_t pixel[5];
  int64_t lower[5], upper[5];
  int step[5];
  pixel[0] = coords[0];
  step[0] = desc.elementStride(0);
  for (int dim = 1; dim < channelDim; ++dim) {
    pixel[dim] = coords[dim];
    lower[dim] = desc.im2colCorner(dim, /*upper=*/false);
    upper[dim] = desc.shape(dim) + desc.im2colCorner(dim, /*upper=*/true);
    step[dim] = desc.elementStride(dim);
  }

  int64_t firstByte = firstChannel * channelBits / 8;
  int rowBytes =
      static_cast<int>((endChannel * channelBits + 7) / 8 - firstByte);
  for (int row = 0; row < blockShape[0]; ++row) {
    if (row % numWarps == warpId) {
      bool inBounds = pixel[0] >= 0 && pixel[0] < desc.shape(0);
      uintptr_t address = desc.base + firstByte;
      address += pixel[0] * desc.byteStride(0);
      for (int dim = 1; dim < channelDim; ++dim) {
        // PTX im2col offsets are unsigned, including the rank-3 16-bit offset.
        int64_t coord = pixel[dim] + static_cast<uint16_t>(offsets[dim - 1]);
        inBounds &= coord >= 0 && coord < desc.shape(dim);
        address += coord * desc.byteStride(dim);
      }
      if (inBounds)
        handleRow(address, rowBytes);
    }

    // Advance through the spatial pixel box, then into the next image. The
    // filter offsets move the accessed coordinates along with the pixel box.
    for (int dim = channelDim - 1; dim >= 0; --dim) {
      pixel[dim] += step[dim];
      if (dim == 0 || pixel[dim] < upper[dim])
        break;
      pixel[dim] = lower[dim];
    }
  }
}
#endif

} // namespace gsan
