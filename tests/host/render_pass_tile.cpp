#include "mullion_render_pass_tile.hpp"
#include <cassert>
#include <cstdio>
#include <vector>

using namespace mullion;

int
main() {
  int alloc_a = 1, alloc_b = 2;

  // 1. Store action downgrade on discard / full clear.
  assert(DowngradeStoreActionOnDiscard(WMTStoreActionStore) == WMTStoreActionDontCare);
  assert(DowngradeStoreActionOnDiscard(WMTStoreActionStoreAndMultisampleResolve) == WMTStoreActionMultisampleResolve);
  assert(DowngradeStoreActionOnDiscard(WMTStoreActionDontCare) == WMTStoreActionDontCare);
  assert(DowngradeStoreActionOnDiscard(WMTStoreActionMultisampleResolve) == WMTStoreActionMultisampleResolve);

  // 2. Standalone resolve pass honors discards_src.
  assert(ResolvePassStoreAction(false) == WMTStoreActionStoreAndMultisampleResolve);
  assert(ResolvePassStoreAction(true) == WMTStoreActionMultisampleResolve);

  // 3. Read-only depth/stencil guard prevents unsafe DontCare downgrade during SRV sampling.
  assert(CanDowngradeDepthStencilStore(0, kRenderPassDiscardDepth));
  assert(CanDowngradeDepthStencilStore(0, kRenderPassDiscardStencil));
  assert(!CanDowngradeDepthStencilStore(1, kRenderPassDiscardDepth));
  assert(CanDowngradeDepthStencilStore(1, kRenderPassDiscardStencil));
  assert(CanDowngradeDepthStencilStore(2, kRenderPassDiscardDepth));
  assert(!CanDowngradeDepthStencilStore(2, kRenderPassDiscardStencil));
  assert(!CanDowngradeDepthStencilStore(3, kRenderPassDiscardDepth));
  assert(!CanDowngradeDepthStencilStore(3, kRenderPassDiscardStencil));

  // 4. Per-plane discard matching on combined depth-stencil attachment.
  auto stencil_only = RenderPassDiscardSpec::Whole(&alloc_a, kRenderPassDiscardStencil);
  assert(!stencil_only.matches(&alloc_a, 0, 1, 0, 1, 0, 0, kRenderPassDiscardDepth));
  assert(stencil_only.matches(&alloc_a, 0, 1, 0, 1, 0, 0, kRenderPassDiscardStencil));
  assert(!stencil_only.matches(&alloc_a, 0, 1, 0, 1, 0, 0, kRenderPassDiscardColor));
  assert(!stencil_only.matches(&alloc_b, 0, 1, 0, 1, 0, 0, kRenderPassDiscardStencil));

  // 5. Subresource-scoped discard matches only the exact mip/array/depth_plane/array_length.
  auto mip2_slice3 = RenderPassDiscardSpec::Subresource(&alloc_a, 2, 3, 3, 4, 0, 1, kRenderPassDiscardColor);
  assert(mip2_slice3.matches(&alloc_a, 2, 3, 3, 4, 0, 1, kRenderPassDiscardColor));
  assert(!mip2_slice3.matches(&alloc_a, 0, 1, 3, 4, 0, 1, kRenderPassDiscardColor));
  assert(!mip2_slice3.matches(&alloc_a, 2, 3, 0, 1, 0, 1, kRenderPassDiscardColor));
  assert(!mip2_slice3.matches(&alloc_a, 2, 3, 3, 4, 1, 1, kRenderPassDiscardColor));
  assert(!mip2_slice3.matches(&alloc_a, 2, 3, 3, 4, 0, 2, kRenderPassDiscardColor));
  assert(!mip2_slice3.matches(&alloc_a, 2, 3, 3, 4, 0, 1, kRenderPassDiscardDepth));

  // 6. Pending discard cancellation strips only cleared planes and preserves orthogonal planes.
  std::vector<RenderPassDiscardSpec> pending;
  pending.push_back(RenderPassDiscardSpec::Whole(&alloc_a, kRenderPassDiscardDepth | kRenderPassDiscardStencil));
  pending.push_back(RenderPassDiscardSpec::Subresource(&alloc_b, 1, 2, 0, 1, 0, 0, kRenderPassDiscardColor));

  assert(HasPendingDiscard(pending, &alloc_a, 0, 1, 0, 1, 0, 0, kRenderPassDiscardDepth));
  assert(HasPendingDiscard(pending, &alloc_a, 0, 1, 0, 1, 0, 0, kRenderPassDiscardStencil));

  CancelPendingDiscards(pending, &alloc_a, kRenderPassDiscardDepth);
  assert(!HasPendingDiscard(pending, &alloc_a, 0, 1, 0, 1, 0, 0, kRenderPassDiscardDepth));
  assert(HasPendingDiscard(pending, &alloc_a, 0, 1, 0, 1, 0, 0, kRenderPassDiscardStencil));
  assert(HasPendingDiscard(pending, &alloc_b, 1, 2, 0, 1, 0, 0, kRenderPassDiscardColor));

  CancelPendingDiscards(pending, &alloc_a, kRenderPassDiscardStencil);
  assert(pending.size() == 1);
  assert(pending[0].allocation == &alloc_b);

  std::puts("PASS: host_render_pass_tile");
  return 0;
}
