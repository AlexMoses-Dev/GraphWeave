# Representing groups of graphs with variational autoencoders

> **Stage 1 is available** — [Run the CPU demo](#run-the-cpu-demo) to train and evaluate the two undirected baseline models on synthetic graphs. This overview covers my doctoral research at Warwick.

Can one generated graph stand in for a group of similar graphs? A second question turned out to be just as important. Can the model work out which graphs belong together in the first place?

![Group-aware training reduced the structural gap from 0.337 to 0.052 and from 0.316 to 0.031 on the two partitions](assets/gap.svg)

A medoid is an actual graph chosen to represent a cluster. I compared both decoders on exactly the same groups, then repeated the comparison with groups formed by the other model. In both cases the group-aware decoder came closer to the medoid on every seed. The medoid still performed better on average.

**Could the model discover the groups?** In this 1.x study, agreement with the synthetic labels remained near chance. The improvement above measures how well a model represents an existing group.

[See the six paired comparisons from the 1.x study (CSV)](assets/gap.csv)

## What a reconstruction looks like

![Three synthetic graph families, each with the original graph, an individual reconstruction and a sample decoded from the cluster centre](assets/reconstruction.png)

*Earlier reconstruction diagnostic, baseline seed 11. Each graph has its own layout. Read across each row to compare connections, not node positions.*

The middle row shows why I measured more than node count. All three graphs have 48 nodes, but the individual reconstruction contains a disconnected pair. This diagnostic predates the group-training comparison above.

### Before sampling the edges

![Predicted edge probabilities for three synthetic graphs with 32 nodes each](assets/edges.png)

The earlier baseline produced these probabilities before sampling individual connections. In the hub example, a bright row and its matching column show a node with many likely neighbours. Each panel uses the saved node order for that graph.

## What I built

My supervisor proposed the overall approach of encoding, clustering and decoding graphs. I developed the models and most of the experimental software, including graph-level autoencoders, variational autoencoders, node matching, resumable training and reconstruction diagnostics.

One message-passing model reconstructed directed edges, their weights and node attributes. I ran comparisons across random seeds and plotted generated prototypes alongside medoids on held-out graphs.

## Experimental settings

- The original undirected benchmark contained 3,000 synthetic graphs with 20–50 nodes.
- Later tests used directed, weighted graphs with 12–24 nodes and one continuous attribute per node.

### What the earlier undirected baseline showed

Would I have picked the same model for reconstructing edges and finding groups? I trained both models with three random seeds on the same 3,000 graphs. Within each split, I matched node and edge counts across the hub, community and small-world families.

| Model | Edge reconstruction error (BCE, lower is better) | Agreement with graph families (ARI, higher is better) |
| --- | ---: | ---: |
| Autoencoder | 0.2624–0.2641 | 0.013–0.039 |
| Variational autoencoder | 0.2669–0.2679 | 0.522–0.525 |

*Ranges across three seeds on held-out graphs. After clustering, I measured agreement with the family labels using the adjusted Rand index (ARI).*

The autoencoder reconstructed edges more accurately on every seed. The variational autoencoder did a better job of grouping graphs by family. Even so, in all six runs the medoid represented held-out graphs better on average than the decoded cluster centre.

Each model formed its own groups in this baseline. In the 1.x comparison above, I held the groups fixed so I could compare the decoders directly.

**Tools** — Python, PyTorch, NetworkX, igraph, NumPy, SciPy, scikit-learn, Matplotlib and pytest. I used CPU runs for testing and CUDA on a single RTX 3090 for local experiments.

## Run the CPU demo

From the repository root in Windows PowerShell with [uv](https://docs.astral.sh/uv/) and Python 3.14 installed, run

```powershell
uv venv --python 3.14
uv pip install -r requirements-cpu.txt -e .
powershell -ExecutionPolicy Bypass -File .\scripts\run-smoke.ps1
```

The script runs the tests and trains both models for two epochs on a 90-graph dataset. Allow about 35 seconds after installation on the tested Windows machine (Python 3.14.0). This small run checks the pipeline. The baseline results above come from the separate 3,000-graph study.

Open `artifacts/smoke/report.md` and follow either model link for plots and prototype comparisons. Repeat the command to resume compatible work. After editing code or settings, add `-Output artifacts/second-run` to the PowerShell script command to start fresh.
