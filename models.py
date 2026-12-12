"""Vision Transformer components.

PatchEmbedding, MLP, TransformerBlock and VisionTransformer. A single
VisionTransformer class covers all three variants through configuration:
independent blocks (standard), one reused block (recurrent), and one reused block
with per-iteration neuron gates (gated recurrent).
"""
