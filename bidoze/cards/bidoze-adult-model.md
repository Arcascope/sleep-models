![Architecture of one F2 network (a) and how the release scores a recording (b)](assets/bidoze-adult-release.png)

| Part | Stored values | Memory | File |
|:---|--:|--:|:---|
| One strand | 631,740 weights | 2.53 MB | |
| Fusion transformer and head | 301,572 weights | 1.21 MB | |
| One F2 network (3 strands + fusion) | 2,196,792 weights | 8.79 MB | |
| Three F2 networks (seeds 0–2) | 6,590,376 weights | 26.36 MB | `model.safetensors`, 26.50 MB |
| Sleep/wake tree | 268 trees: 16,884 split nodes, 17,152 leaves | 0.06 MB | `sleep_wake_tree.safetensors`, 0.08 MB |
| **Whole release** | 6,590,376 weights + the tree | **26.42 MB** | 26.58 MB |

- Memory is the stored values held in memory: 4 bytes per network weight (32-bit floats); 1 byte per tree threshold, feature index and leaf.
- Scoring also needs working memory for the 8-hour window being scored; this is not included.
- Each strand's 228-weight per-strand output head is stored but not used in scoring.
