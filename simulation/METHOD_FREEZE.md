# Method and execution notes

The run configuration and program versions are recorded in each case manifest. See the main README for the case numbering, inferential targets, input snapshots, and point and interval comparisons reported in this article.

The pilot fit yields an influence score for each observation. At a prescribed expected subsample size, the method selects a certainty-inclusion set by minimizing a linearized variance criterion. The remaining observations have a common inclusion probability. Within a subsample, repeated random weights supply point and covariance information. The first perturbation fit supplies the outer point estimate. The comparison implementation uses equal-probability Bernoulli sampling. Use method identifiers new and paper_original for the proposed and comparison estimators.

The archived general-purpose runners also produce auxiliary estimates and calibration diagnostics. The report script selects the estimates used in the manuscript. For coverage it uses the proposed first-order normal intervals and reconstructs the equal-probability intervals from the saved outer-level fits using the comparator's covariance formula.

This English companion note replaces the internal development note of the same name in the original manifests. Its content is informational. The simulation engine and execution drivers have the original byte-level fingerprints. New runs compute their own manifests and use separate output directories.
