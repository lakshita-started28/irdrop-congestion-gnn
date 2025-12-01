**Robust Graph Neural Network for Congestion and IR-Drop Heatmap Prediction on CircuitNet-Vortex (Final Test MSE ≈ 0.10)**

**Problem Statement**

This project explores the use of deep learning to **predict routing congestion and IR-drop heatmaps** for physical design layouts in integrated circuits. 14nm benchmarking data from the CircuitNet-Vortex dataset was used, specifically the "route_npz" and "irdrop_npz" pairs for 95 layouts from HuggingFace. The goal is to provide dense, spatial predictions (heatmaps) of these critical physical design metrics directly from post-routing features, enabling smarter, faster design iteration.

**Background & Motivation**

**Congestion**: Local routing "traffic jams" degrade timing/area and can block successful place & route closure.

**IR-drop**: Excessive voltage drop due to resistive losses in the power grid, leading to chip failures or yield loss.

**Why GNNs?** Routing and physical design are inherently graph-like problems, with nets, cells, pin clusters, and spatial relations—all of which GNNs handle better than CNNs or MLPs.

**Challenges & Issues**

+ The raw dataset (.npz) files are messy: missing keys, inconsistent array shapes, mixes of 2D, 3D arrays, and sometimes corrupted samples.
+ Target normalization is difficult: IR-drop and congestion are on different scales and sparsity, making vanilla MSE ill-posed without preprocessing.
+ Small data regime: Only 95 clean layouts available—models can easily overfit unless carefully regularized.
+ Lack of true netlist-based connectivity forces us to use feature-space k-NN graphs.

**Model and Techniques**

+ **Feature engineering**: Robust sample filtering, shape alignment, clipping of outliers (1st–99th percentile), standardization, and tanh scaling.
+ **Graph construction**: Per-circuit k-NN graph over node features (k=4) for more meaningful learning than self-loop graphs.
+ **Deep GraphSAGE**: 4 graph convolution layers with batch normalization & dropout for deep feature extraction.
+ **Multi-Task Heads**: Two separate output heads for IR-drop and congestion heatmap prediction.
+ **Loss setup**: Weighted multi-task loss, with L1 penalty and tight gradient clipping to control overfitting.
+ **Optimization**: AdamW optimizer, cosine annealing with warm restarts, and early stopping for best validation performance.
+ **Evaluation**: Script generates 6-panel heatmaps for test circuits (true/predicted/error for both outputs) and reports detailed per-circuit and global MSE.

**Results**

Validation/Test MSE:

IR-drop (heatmap): ≈0.10

Congestion (heatmap): ≈0.01

All achieved on test circuits never seen during training.
Per-circuit heatmaps: Visually clear capture of both congestion patterns and IR-drop localization.


**Future Scope**

+ Integrate true netlist/placement connectivity (use DEF/LEF/Verilog parsers) for construction of more physically realistic graphs.
+ Incorporate raw feature data (Vortex-small) for richer node attributes.
+ Experiment with larger datasets and semi-supervised learning for generalizability.
+ Extend to predict other sign-off metrics: timing, yield, or electromigration (EM) risks.

