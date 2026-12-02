# ===== P3b: PRISM v2 encoder (CLIP ViT-B/16) + identity prompt learner (CLIP text encoder) =====
from transformers import CLIPModel, CLIPTokenizer

class PRISMv2(nn.Module):
    """CLIP ViT-B/16 image encoder with
       - modality-specific patch embeddings (RGB / IR), position embeddings interpolated to the 18x9 grid,
       - PRSE blocks on the patch-token map after the blocks in cfg['prse_after'] (identity at init),
       - block-level stochastic depth (regularisation),
       - global CLS -> BNNeck -> ID head, plus n horizontal stripes of patch tokens -> BNNeck -> ID head each,
       - CLIP's visual projection (768 -> 512) on the global feature, compared with the identity text anchors,
       - part tokens for the PID teacher (training only).
    Test descriptor: [global BN, stripe BNs / n] (TransReID convention)."""
    def __init__(self, num_classes, cfg, clip_vision, visual_projection):
        super().__init__()
        import inspect
        vm = clip_vision
        emb = _find_attr(vm, 'embeddings')
        self.patch_v = emb.patch_embedding
        self.patch_i = copy.deepcopy(emb.patch_embedding)
        C = self.patch_v.out_channels
        self.C = C
        self.gh, self.gw = cfg['img_h'] // 16, cfg['img_w'] // 16
        self.cls_token = nn.Parameter(emb.class_embedding.detach().clone().view(1, 1, C))
        pe = emb.position_embedding
        pos = (pe.weight if hasattr(pe, 'weight') else pe).detach().clone().reshape(-1, C)
        g0 = int(round(math.sqrt(pos.shape[0] - 1)))
        grid = pos[1:].reshape(1, g0, g0, C).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(self.gh, self.gw), mode='bicubic', align_corners=False)
        self.pos_embed = nn.Parameter(torch.cat([pos[:1], grid.permute(0, 2, 3, 1).reshape(-1, C)]).unsqueeze(0))
        self.pre_ln = _find_attr(vm, 'pre_layrnorm', 'pre_layernorm', 'pre_ln', 'ln_pre')
        self.blocks = _find_attr(vm, 'encoder.layers', 'encoder.layer', 'layers', 'blocks')
        self.post_ln = _find_attr(vm, 'post_layernorm', 'post_ln', 'ln_post')
        _sig = inspect.signature(self.blocks[0].forward).parameters
        self.n_mask_args = sum(1 for n, p in _sig.items() if n != 'hidden_states' and p.default is inspect.Parameter.empty
                               and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD))
        nb = len(self.blocks)
        self.dp = [cfg['drop_path'] * i / max(1, nb - 1) for i in range(nb)]
        self.v_proj = copy.deepcopy(visual_projection)                       # 768 -> 512, CLIP joint space
        self.prse_after = tuple(cfg['prse_after'])
        self.prse = nn.ModuleList([PRSE(C, cfg['prse_dim'], cfg['prse_bands'], cfg['n_parts']) for _ in self.prse_after])
        self.bnneck = nn.BatchNorm1d(C); self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(C, num_classes, bias=False)
        self.ns = cfg['n_stripes']
        self.s_bn = nn.ModuleList([nn.BatchNorm1d(C) for _ in range(self.ns)])
        self.s_cls = nn.ModuleList([nn.Linear(C, num_classes, bias=False) for _ in range(self.ns)])
        for bn in self.s_bn: bn.bias.requires_grad_(False)
        for lin in [self.classifier, *self.s_cls]: nn.init.normal_(lin.weight, std=0.001)
        self.parts = PartTokens(C, cfg['n_parts'], cfg['tok_dim'])
        print(f'CLIP vision: {nb} blocks, width {C}, grid {self.gh}x{self.gw}, block mask args {self.n_mask_args}, '
              f'stripes {self.ns}, PRSE after {self.prse_after}, drop path max {cfg["drop_path"]}')

    def layer_id(self, name):
        """Depth used for layer-wise LR decay: 0 = embeddings, 1..12 = blocks, 13 = top (post-LN, projection)."""
        if name.startswith(('cls_token', 'pos_embed', 'pre_ln')): return 0
        if name.startswith('blocks.'): return int(name.split('.')[1]) + 1
        return len(self.blocks) + 1          # post_ln, v_proj, patch_v/patch_i (modality stems must adapt)

    def embed(self, x, modality):
        m = modality == 1
        hv = self.patch_v(x[~m]) if (~m).any() else None
        hi = self.patch_i(x[m]) if m.any() else None
        ref = hv if hv is not None else hi
        h = ref.new_empty((x.shape[0],) + tuple(ref.shape[1:]))
        if hv is not None: h[~m] = hv
        if hi is not None: h[m] = hi
        return h.flatten(2).transpose(1, 2)

    def to_map(self, t):
        return t.transpose(1, 2).reshape(t.shape[0], -1, self.gh, self.gw)

    def backbone(self, x, modality):
        B = x.shape[0]
        t = self.embed(x, modality)
        t = torch.cat([self.cls_token.expand(B, -1, -1).to(t.dtype), t], 1) + self.pos_embed.to(t.dtype)
        t = self.pre_ln(t)
        overlap = x.new_zeros(B)
        for i, blk in enumerate(self.blocks):
            out = blk(t, *([None] * self.n_mask_args))
            t_new = out[0] if isinstance(out, (tuple, list)) else out
            if self.training and self.dp[i] > 0:          # stochastic depth on the whole block's residual update
                keep = (torch.rand(B, 1, 1, device=t.device) >= self.dp[i]).to(t.dtype) / (1 - self.dp[i])
                t_new = t + (t_new - t) * keep
            t = t_new
            if i in self.prse_after:
                fm, ov = self.prse[self.prse_after.index(i)](self.to_map(t[:, 1:]))
                t = torch.cat([t[:, :1], fm.flatten(2).transpose(1, 2).to(t.dtype)], 1)
                overlap = overlap + ov.to(overlap.dtype)
        return self.post_ln(t), overlap

    def stripes(self, t):
        if self.ns == 0:
            return []
        s = F.adaptive_avg_pool2d(self.to_map(t[:, 1:]).float(), (self.ns, 1)).squeeze(-1)      # (B, C, ns)
        return [self.s_bn[k](s[:, :, k]) for k in range(self.ns)]

    def clip_embed(self, x, modality):
        """Projected global feature in CLIP's joint space (used by text stage 1)."""
        t, _ = self.backbone(x, modality)
        return self.v_proj(t[:, 0])

    def forward(self, x, modality):
        t, overlap = self.backbone(x, modality)
        g = t[:, 0]
        bn = self.bnneck(g)
        sb = self.stripes(t)
        desc = torch.cat([bn.float()] + [b.float() / max(1, self.ns) for b in sb], 1)
        if not self.training:
            return desc                                                       # (B, 768 * (1 + ns))
        tokens, ov4 = self.parts(self.to_map(t[:, 1:]), g)
        out = dict(feat=g, bn=bn, desc=desc, logits=self.classifier(bn), proj=self.v_proj(g),
                   tokens=tokens, overlap=overlap + ov4.to(overlap.dtype))
        if self.ns:
            out['part_logits'] = torch.stack([self.s_cls[k](sb[k]) for k in range(self.ns)], 1)   # (B, ns, NC)
        return out


class IDPrompt(nn.Module):
    """CLIP-ReID-style identity prompts: 'A photo of a X X X X person.' where the X token embeddings are learned
    per identity; the CLIP text encoder stays frozen. A forward hook on the token-embedding layer swaps in the
    learned tokens, so the library's own text forward (causal mask, EOS pooling) is used unchanged."""
    def __init__(self, text_model, text_projection, tokenizer, num_classes, n_ctx):
        super().__init__()
        self.text, self.proj = text_model, text_projection
        for p in list(self.text.parameters()) + list(self.proj.parameters()):
            p.requires_grad_(False)
        ids = tokenizer('A photo of a ' + ' '.join(['X'] * n_ctx) + ' person.', return_tensors='pt')['input_ids']
        x_id = tokenizer('X', add_special_tokens=False)['input_ids'][0]
        pos = (ids[0] == x_id).nonzero().flatten().tolist()
        assert len(pos) == n_ctx, (ids, x_id)
        self.register_buffer('ids', ids)
        self.pos = pos
        tok = _find_attr(self.text, 'embeddings.token_embedding', 'text_model.embeddings.token_embedding')
        self.ctx = nn.Parameter(torch.randn(num_classes, n_ctx, tok.embedding_dim) * 0.02)
        self._cur = None
        tok.register_forward_hook(self._swap)

    def _swap(self, module, inp, out):
        if self._cur is None:
            return out
        out = out.clone()
        out[:, self.pos] = self._cur.to(out.dtype)
        return out

    def forward(self, labels):
        self._cur = self.ctx[labels]
        try:
            o = self.text(input_ids=self.ids.expand(labels.shape[0], -1))
        finally:
            self._cur = None
        pooled = o.pooler_output if hasattr(o, 'pooler_output') else o[1]
        return self.proj(pooled)


def load_clip(name):
    clip = CLIPModel.from_pretrained(name)
    vision = _find_attr(clip, 'vision_model', 'vision')
    text = _find_attr(clip, 'text_model', 'text')
    scale = float(clip.logit_scale.detach().exp())
    return vision, clip.visual_projection, text, clip.text_projection, scale

print('PRISM v2 encoder and identity prompt learner defined')
