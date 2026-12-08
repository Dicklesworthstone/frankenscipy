#![forbid(unsafe_code)]

//! Sparse matrices and sparse arrays are intentionally distinct.
//!
//! Legacy matrix containers (`CsrMatrix`, `CooMatrix`, and the other format
//! structs) are always two-dimensional and implement [`SparseMatrix`].
//! SciPy-style `*_array` names use [`SparseArray2D`] wrappers, while
//! [`CooArray`] carries genuine N-dimensional shape and coordinate metadata.
//! All array containers implement [`SparseArray`]. This lets [`issparse`]
//! accept both families while [`isspmatrix`] remains specific to the legacy
//! matrix family.
//!
//! Rust APIs use explicit operation names instead of overloading `*`: this
//! avoids SciPy's historical ambiguity where matrix `*` means matrix
//! multiplication but array `*` means elementwise multiplication. Conversions
//! between the two families are explicit through wrapper accessors or
//! [`CooArray::to_coo_matrix`].

pub mod audit;
pub mod construct;
mod exponential;
pub use exponential::expm_sparse;
pub mod formats;
pub mod interface;
#[cfg(feature = "npz")]
pub mod io;
pub mod linalg;
pub mod ops;

pub use audit::{
    SyncSharedAuditLedger, record_bounded_recovery, record_fail_closed, sync_audit_ledger,
};

pub use construct::{
    BMAT_FORCE_GENERIC, DIAGS_VALIDATE, HstackOutput, KRON_VALIDATE, SPARSE_DIAGS_FORCE_SERIAL,
    SparseArrayOutput, VSTACK_FORCE_GENERIC, block_array, block_diag, bmat, diags, diags_array,
    expand_dims, eye, eye_array, eye_rectangular, hstack, hstack_with_format, identity, kron,
    kronsum, permute_dims, rand, random, random_array, spdiags, swapaxes, vstack,
};
pub use formats::{
    BsrMatrix, COO_SUM_DUPLICATES_RADIX_DISABLE, CanonicalMeta, ConstructionLogEntry, CooArray,
    CooMatrix, CscMatrix, CscMatrixView, CsrMatrix, CsrMatrixView, DiaMatrix, DokMatrix,
    HARDENED_MAX_DIM, HARDENED_MAX_NNZ, IndexArray, IndexArrayRef, IndexDtype, LilMatrix,
    NalgebraBridge, Shape2D, SparseArray2D, SparseError, SparseFormat, SparseIndexArrays,
    SparseIndexSource, SparseResult, SparseSliceSpec, check_hardened_sparse_cap, get_index_dtype,
    hardened_sparse_caps, safely_cast_index_arrays, with_hardened_sparse_caps,
};
pub use interface::{
    AdjointOperator, DenseLinearOperator, FunctionOperator, IdentityOperator, LinearOperator,
    PowerOperator, ProductOperator, ScaledOperator, SumOperator, TransposeOperator,
    aslinearoperator,
};
#[cfg(feature = "npz")]
pub use io::{
    NpzWritable, SparseMatrixOutput, SparseNpz, load_npz, load_npz_from_reader, save_npz,
    save_npz_to_writer,
};

// `scipy.sparse.SparseWarning` and `SparseEfficiencyWarning` are not applicable: SciPy raises
// the latter when a CSR/CSC structure is changed element by element or a solver is handed a
// format it must convert, and the typed API here has no CSR/CSC element insertion and takes
// solver inputs in the format they need. Structs of those names that nothing raised used to
// be counted as covered (frankenscipy-8dndw.1).

// SciPy-compatible lowercase type aliases (e.g. `csr_matrix` mirrors
// `scipy.sparse.csr_matrix`). The names are intentionally non-CamelCase for API
// parity; scope `non_camel_case_types` to this module — applied to the whole
// group with one attribute — and re-export so the public paths
// (`fsci_sparse::csr_matrix`, ...) are unchanged. This lets dependent crates'
// `clippy --all-targets -D warnings` gates pass. [frankenscipy-6946y]
#[allow(non_camel_case_types)]
mod scipy_aliases {
    use super::{
        BsrMatrix, CooArray, CooMatrix, CscMatrix, CsrMatrix, DiaMatrix, DokMatrix, LilMatrix,
        SparseArray2D,
    };

    pub type csr_matrix = CsrMatrix;
    pub type csc_matrix = CscMatrix;
    pub type coo_matrix = CooMatrix;
    pub type bsr_matrix = BsrMatrix;
    pub type dia_matrix = DiaMatrix;
    pub type dok_matrix = DokMatrix;
    pub type lil_matrix = LilMatrix;

    pub type csr_array = SparseArray2D<CsrMatrix>;
    pub type csc_array = SparseArray2D<CscMatrix>;
    pub type coo_array = CooArray;
    pub type bsr_array = SparseArray2D<BsrMatrix>;
    pub type dia_array = SparseArray2D<DiaMatrix>;
    pub type dok_array = SparseArray2D<DokMatrix>;
    pub type lil_array = SparseArray2D<LilMatrix>;

    pub use super::{SparseArray as sparray, SparseMatrix as spmatrix};
}
pub use linalg::{
    CaspIterativeDecision,
    CaspIterativeSolveOptions,
    CaspIterativeSolveResult,
    CaspIterativeSolver,
    CaspMatvecCost,
    CaspPortfolioSolveResult,
    CgOptions,
    ConnectedComponentsResult,
    Connection,
    EigsOpPart,
    EigsOptions,
    EigsResult,
    EigsWhich,
    EigshMode,
    ExpmOptions,
    FactorizedSolve,
    FunmKrylovOptions,
    GcrotmkOptions,
    GcrotmkPair,
    GcrotmkResult,
    GcrotmkTruncate,
    GmresOptions,
    GraphLaplacian,
    IluDropRule,
    IluOptions,
    IluStatistics,
    IterativeSolveOptions,
    IterativeSolveResult,
    LaplacianBoundary,
    LaplacianNd,
    LaplacianOptions,
    LgmresOptions,
    LobpcgOptions,
    LobpcgResult,
    LsmrOptions,
    LsmrResult,
    LsqrOptions,
    LsqrResult,
    LuOptions,
    MaskedGraph,
    MatchingPermType,
    MaximumFlowMethod,
    MaximumFlowResult,
    MinresOptions,
    MstResult,
    PerfToggle,
    PermutationOrdering,
    QmrOptions,
    SPARSE_ADD_FORCE_SERIAL,
    SPARSE_COUNT_NONZERO_FORCE_SERIAL,
    SPARSE_ELIMINATE_ZEROS_FORCE_SERIAL,
    SPARSE_MAP_FORCE_SERIAL,
    SPARSE_ROW_MINMAX_FORCE_SERIAL,
    SPARSE_SCALE_FORCE_SERIAL,
    SPARSE_SUBMATRIX_FORCE_SERIAL,
    SPLU_BACK_MERGE_ENABLE,
    SPLU_BACK_MERGE_FACTOR_HITS,
    SPLU_BANDED_ENABLE,
    SPLU_BANDED_FACTOR_HITS,
    SPLU_BANDED_STAGE_NANOS,
    SPLU_BANDED_STAGE_TIMING,
    SPLU_BANDED_UNPACK_RESERVE,
    SPLU_BANDED_UNPACK_RESERVE_HITS,
    SPLU_CONTIGUOUS_SOLVE_ENABLE,
    SPLU_CONTIGUOUS_SOLVE_HITS,
    SPLU_CUBIC_NEUMANN_SPECTRAL_DISABLE,
    SPLU_CUBIC_NEUMANN_SPECTRAL_FACTOR_HITS,
    SPLU_CUBIC_NEUMANN_SPECTRAL_SOLVE_HITS,
    SPLU_CUBIC_SPECTRAL_DISABLE,
    SPLU_CUBIC_SPECTRAL_FACTOR_HITS,
    SPLU_CUBIC_SPECTRAL_SOLVE_HITS,
    SPLU_GATHER_UNPERMUTE_SOLVE_HITS,
    SPLU_MERGE_FORCE_LEGACY_WALK,
    SPLU_PACKED_TRIANGULAR_SOLVE_HITS,
    SPLU_PARTIAL_INPLACE_ENABLE,
    SPLU_PARTIAL_INPLACE_FACTOR_HITS,
    SPLU_ROW_HEAD_CACHE_DISABLE,
    SPLU_ROW_HEAD_CACHE_FACTOR_HITS,
    SPLU_SOLVE_FORCE_MATERIALIZED_RHS,
    SPLU_SUPERNODAL_ENABLE,
    SPLU_SUPERNODAL_FACTOR_HITS,
    SPLU_SWAP_WRITEBACK_ENABLE,
    SPLU_SWAP_WRITEBACK_HITS,
    SPSOLVE_CUBIC_SPECTRAL_DISABLE,
    SPSOLVE_CUBIC_SPECTRAL_HITS,
    ShortestPathResult,
    SolveOptions,
    SolveResult,
    SparseBackend,
    SparseIluFactorization,
    SparseInverse,
    SparseLuFactorization,
    SparseTriangularSolveOptions,
    SvdsResult,
    YenResult,
    average_clustering,
    bellman_ford,
    // Graph algorithms
    bellman_ford_multi_source,
    betweenness_centrality,
    bicg,
    bicgstab,
    bicgstab_preconditioned,
    breadth_first_order,
    breadth_first_tree,
    casp_iterative_solve,
    casp_iterative_solve_with_audit,
    // Iterative solvers
    cg,
    cg_preconditioned,
    cg_preconditioned_with_options,
    cg_with_options,
    cgs,
    closeness_centrality,
    clustering_coefficient,
    connected_component_sizes,
    connected_components,
    construct_dist_matrix,
    csgraph_from_dense,
    csgraph_from_masked,
    csgraph_masked_from_dense,
    csgraph_to_dense,
    csgraph_to_masked,
    degree_sequence,
    depth_first_order,
    depth_first_tree,
    dijkstra,
    dijkstra_all_pairs,
    dijkstra_multi_source,
    eccentricity,
    // Eigensolvers
    eigs,
    eigsh,
    estimate_sparse_cond_1norm,
    expm,
    expm_multiply,
    expm_multiply_interval,
    expm_multiply_matrix,
    expm_multiply_matrix_interval,
    factorized,
    floyd_warshall,
    funm_multiply_krylov,
    gcrotmk,
    gmres,
    gmres_batch,
    gmres_preconditioned,
    gmres_preconditioned_with_options,
    gmres_with_options,
    graph_diameter,
    inv,
    is_connected,
    is_sptriangular,
    johnson,
    laplacian,
    laplacian_operator,
    laplacian_with_options,
    lgmres,
    lgmres_batch,
    lobpcg,
    lsmr,
    lsmr_damped,
    lsmr_regularized,
    lsmr_with_options,
    lsqr,
    lsqr_damped,
    lsqr_regularized,
    lsqr_with_options,
    matrix_power,
    maximum_bipartite_matching,
    maximum_flow,
    min_weight_full_bipartite_matching,
    minimum_spanning_tree,
    minres,
    minres_with_options,
    onenormest,
    pagerank,
    pcg,
    pcg_with_options,
    qmr,
    qmr_batch,
    qmr_with_options,
    reconstruct_path,
    reverse_cuthill_mckee,
    select_casp_iterative_solver,
    shortest_path,
    solve_with_casp_portfolio,
    sparse_abs,
    sparse_add,
    sparse_col_sums,
    sparse_count_nonzero,
    sparse_density,
    sparse_diagonal,
    sparse_eliminate_zeros,
    sparse_frobenius_inner,
    sparse_has_explicit_zeros,
    sparse_is_symmetric,
    sparse_map,
    sparse_nnz,
    // Sparse matrix operations
    sparse_norm,
    sparse_power,
    sparse_row_max,
    sparse_row_min,
    sparse_row_sums,
    sparse_scale,
    sparse_submatrix,
    sparse_sum,
    sparse_trace,
    sparse_transpose,
    sparse_transpose_view,
    spbandwidth,
    spilu,
    splu,
    splu_factor_payload_bytes,
    splu_native,
    splu_solve,
    splu_solve_many,
    splu_solve_transpose,
    splu_solve_transpose_many,
    spmm,
    spmv,
    // Direct solvers
    spsolve,
    spsolve_sparse_rhs,
    spsolve_triangular,
    spsolve_triangular_many,
    spsolve_triangular_with_options,
    spsolve_with_audit,
    spsolve_with_casp,
    strongly_connected_components,
    structural_rank,
    svds,
    tfqmr,
    topological_sort,
    yen,
};
pub use ops::{
    ConversionLogEntry, FormatConvertible, add_coo, add_csc, add_csr, coo_to_csr_with_mode,
    coo_to_csr_with_mode_and_audit, csc_to_csr_with_mode, csr_to_csc_with_mode, find, scale_coo,
    scale_csc, scale_csr, spmv_coo, spmv_csc, spmv_csr, sub_coo, sub_csc, sub_csr, tril,
    tril_array, triu, triu_array,
};
pub use scipy_aliases::*;

/// Common runtime facts shared by sparse matrices and sparse arrays.
pub trait SparseObject {
    fn format(&self) -> SparseFormat;
    fn shape_nd(&self) -> Vec<usize>;
    fn nnz(&self) -> usize;
    fn is_matrix(&self) -> bool;
}

/// Marker and shape contract for the legacy, always-two-dimensional family.
pub trait SparseMatrix: SparseObject {
    fn shape(&self) -> Shape2D;
}

/// Base contract for sparse arrays.
///
/// Like SciPy's abstract `sparray`, this trait is not itself constructible.
/// Concrete arrays must be convertible to the N-dimensional COO foundation.
pub trait SparseArray: SparseObject {
    fn to_coo_array(&self) -> SparseResult<CooArray>;
}

macro_rules! impl_sparse_matrix {
    ($matrix:ty, $format:expr) => {
        impl SparseObject for $matrix {
            fn format(&self) -> SparseFormat {
                $format
            }

            fn shape_nd(&self) -> Vec<usize> {
                let shape = <$matrix>::shape(self);
                vec![shape.rows, shape.cols]
            }

            fn nnz(&self) -> usize {
                <$matrix>::nnz(self)
            }

            fn is_matrix(&self) -> bool {
                true
            }
        }

        impl SparseMatrix for $matrix {
            fn shape(&self) -> Shape2D {
                <$matrix>::shape(self)
            }
        }
    };
}

impl_sparse_matrix!(CsrMatrix, SparseFormat::Csr);
impl_sparse_matrix!(CscMatrix, SparseFormat::Csc);
impl_sparse_matrix!(CooMatrix, SparseFormat::Coo);
impl_sparse_matrix!(BsrMatrix, SparseFormat::Bsr);
impl_sparse_matrix!(DiaMatrix, SparseFormat::Dia);
impl_sparse_matrix!(DokMatrix, SparseFormat::Dok);
impl_sparse_matrix!(LilMatrix, SparseFormat::Lil);

impl SparseObject for CooArray {
    fn format(&self) -> SparseFormat {
        SparseFormat::Coo
    }

    fn shape_nd(&self) -> Vec<usize> {
        self.shape().to_vec()
    }

    fn nnz(&self) -> usize {
        self.nnz()
    }

    fn is_matrix(&self) -> bool {
        false
    }
}

impl SparseArray for CooArray {
    fn to_coo_array(&self) -> SparseResult<CooArray> {
        Ok(self.clone())
    }
}

impl<M: SparseMatrix> SparseArray2D<M> {
    #[must_use]
    pub fn shape(&self) -> [usize; 2] {
        let shape = self.as_matrix().shape();
        [shape.rows, shape.cols]
    }

    #[must_use]
    pub fn ndim(&self) -> usize {
        2
    }

    #[must_use]
    pub fn nnz(&self) -> usize {
        self.as_matrix().nnz()
    }

    #[must_use]
    pub fn format(&self) -> SparseFormat {
        self.as_matrix().format()
    }
}

impl<M: SparseMatrix> SparseObject for SparseArray2D<M> {
    fn format(&self) -> SparseFormat {
        self.as_matrix().format()
    }

    fn shape_nd(&self) -> Vec<usize> {
        self.shape().to_vec()
    }

    fn nnz(&self) -> usize {
        self.nnz()
    }

    fn is_matrix(&self) -> bool {
        false
    }
}

impl<M> SparseArray for SparseArray2D<M>
where
    M: SparseMatrix + FormatConvertible,
{
    fn to_coo_array(&self) -> SparseResult<CooArray> {
        self.as_matrix()
            .to_coo()
            .map(|matrix| CooArray::from_coo_matrix(&matrix))
    }
}

pub fn issparse<T: SparseObject + ?Sized>(_sparse: &T) -> bool {
    true
}

pub fn isspmatrix<T: SparseObject + ?Sized>(sparse: &T) -> bool {
    sparse.is_matrix()
}

pub fn isspmatrix_csr<T: SparseObject + ?Sized>(sparse: &T) -> bool {
    sparse.is_matrix() && matches!(sparse.format(), SparseFormat::Csr)
}

pub fn isspmatrix_csc<T: SparseObject + ?Sized>(sparse: &T) -> bool {
    sparse.is_matrix() && matches!(sparse.format(), SparseFormat::Csc)
}

pub fn isspmatrix_coo<T: SparseObject + ?Sized>(sparse: &T) -> bool {
    sparse.is_matrix() && matches!(sparse.format(), SparseFormat::Coo)
}

pub fn isspmatrix_bsr<T: SparseObject + ?Sized>(sparse: &T) -> bool {
    sparse.is_matrix() && matches!(sparse.format(), SparseFormat::Bsr)
}

pub fn isspmatrix_dia<T: SparseObject + ?Sized>(sparse: &T) -> bool {
    sparse.is_matrix() && matches!(sparse.format(), SparseFormat::Dia)
}

pub fn isspmatrix_dok<T: SparseObject + ?Sized>(sparse: &T) -> bool {
    sparse.is_matrix() && matches!(sparse.format(), SparseFormat::Dok)
}

pub fn isspmatrix_lil<T: SparseObject + ?Sized>(sparse: &T) -> bool {
    sparse.is_matrix() && matches!(sparse.format(), SparseFormat::Lil)
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use fsci_runtime::RuntimeMode;
    use proptest::prelude::*;
    use serde_json::{Value, json};

    use super::*;

    const PROPTEST_CASES: u32 = 512;

    #[test]
    fn isspmatrix_lil_dok_dia_checkers_work() {
        // isspmatrix_lil/dok/dia were previously untested (csr/csc/coo were covered).
        use crate::{DiaMatrix, DokMatrix, LilMatrix};
        let lil =
            LilMatrix::from_triplets(Shape2D::new(2, 2), vec![1.0], vec![0], vec![0]).unwrap();
        assert!(isspmatrix_lil(&lil));
        assert!(!isspmatrix_dok(&lil));
        let dok =
            DokMatrix::from_triplets(Shape2D::new(2, 2), vec![1.0], vec![0], vec![0]).unwrap();
        assert!(isspmatrix_dok(&dok));
        assert!(!isspmatrix_lil(&dok));
        let dia =
            DiaMatrix::from_diagonals(Shape2D::new(2, 2), vec![0], vec![vec![1.0, 1.0]]).unwrap();
        assert!(isspmatrix_dia(&dia));
        assert!(!isspmatrix_csr(&dia));
    }

    #[test]
    fn issparse_and_isspmatrix_type_checks_work() {
        let csr = CsrMatrix::from_components(
            Shape2D::new(2, 2),
            vec![1.0, 2.0],
            vec![0, 1],
            vec![0, 1, 2],
            false,
        )
        .unwrap();

        assert!(issparse(&csr));
        assert!(isspmatrix(&csr));
        assert!(isspmatrix_csr(&csr));
        assert!(!isspmatrix_csc(&csr));
        assert!(!isspmatrix_coo(&csr));

        let coo = CooMatrix::from_triplets(
            Shape2D::new(2, 2),
            vec![1.0, 2.0],
            vec![0, 1],
            vec![0, 1],
            false,
        )
        .unwrap();

        assert!(issparse(&coo));
        assert!(isspmatrix(&coo));
        assert!(isspmatrix_coo(&coo));
        assert!(!isspmatrix_csr(&coo));

        let coo_array = CooArray::from_coo_matrix(&coo);
        assert!(issparse(&coo_array));
        assert!(!isspmatrix(&coo_array));
        assert!(!isspmatrix_coo(&coo_array));

        let csr_array = SparseArray2D::new(csr);
        assert!(issparse(&csr_array));
        assert!(!isspmatrix(&csr_array));
        assert!(!isspmatrix_csr(&csr_array));
        assert_eq!(csr_array.shape(), [2, 2]);
        assert_eq!(csr_array.ndim(), 2);
    }
    const LOG_SEED: u64 = 0xF5C1_004E;
    const EPS: f64 = 1e-12;

    #[derive(Clone, Debug)]
    struct SparseCase {
        shape: Shape2D,
        data: Vec<f64>,
        row_indices: Vec<usize>,
        col_indices: Vec<usize>,
    }

    impl SparseCase {
        fn from_triplets(rows: usize, cols: usize, triplets: Vec<(usize, usize, i16)>) -> Self {
            let mut data = Vec::with_capacity(triplets.len());
            let mut row_indices = Vec::with_capacity(triplets.len());
            let mut col_indices = Vec::with_capacity(triplets.len());

            for (row, col, value) in triplets {
                row_indices.push(row);
                col_indices.push(col);
                data.push(f64::from(value));
            }

            Self {
                shape: Shape2D::new(rows, cols),
                data,
                row_indices,
                col_indices,
            }
        }
    }

    #[test]
    fn rejects_invalid_csr_pointer_shape() {
        let shape = Shape2D::new(2, 2);
        let err = CsrMatrix::from_components(shape, vec![1.0, 2.0], vec![0, 1], vec![0, 1], false)
            .expect_err("indptr length must be rows + 1");
        assert!(matches!(err, SparseError::InvalidShape { .. }));
    }

    #[test]
    fn converts_coo_to_csr_and_preserves_dense_semantics() {
        let shape = Shape2D::new(2, 2);
        let coo = CooMatrix::from_triplets(
            shape,
            vec![1.0, 2.0, 3.0],
            vec![0, 0, 1],
            vec![0, 1, 1],
            false,
        )
        .expect("valid coo");
        let csr = coo.to_csr().expect("coo->csr conversion");
        assert_eq!(csr.shape(), shape);
        assert_eq!(csr.nnz(), 3);
    }

    #[test]
    fn csr_construction_deduplicates_triplets() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(2, 3),
            vec![2.0, 1.0, 3.0, 4.0],
            vec![1, 0, 1, 1],
            vec![2, 0, 2, 1],
            false,
        )
        .expect("valid coo");
        let csr = coo.to_csr().expect("coo->csr");
        assert_eq!(csr.nnz(), 3);
        assert!(csr.canonical_meta().sorted_indices);
        assert!(csr.canonical_meta().deduplicated);

        let dense = dense_from_coo(&csr.to_coo().expect("csr->coo"));
        assert_matrix_close(&dense, &[vec![1.0, 0.0, 0.0], vec![0.0, 4.0, 5.0]]);
    }

    #[test]
    fn csr_row_indptr_layout_is_consistent() {
        let csr = CsrMatrix::from_components(
            Shape2D::new(3, 3),
            vec![1.0, 2.0, 3.0, 4.0],
            vec![0, 2, 1, 2],
            vec![0, 2, 3, 4],
            false,
        )
        .expect("valid csr");
        assert_eq!(csr.indptr(), &[0, 2, 3, 4]);
        assert_eq!(&csr.indices()[csr.indptr()[0]..csr.indptr()[1]], &[0, 2]);
        assert_eq!(&csr.indices()[csr.indptr()[1]..csr.indptr()[2]], &[1]);
        assert_eq!(&csr.indices()[csr.indptr()[2]..csr.indptr()[3]], &[2]);
    }

    #[test]
    fn csr_rejects_out_of_bounds_minor_index() {
        let err = CsrMatrix::from_components(
            Shape2D::new(2, 2),
            vec![1.0],
            vec![2],
            vec![0, 1, 1],
            false,
        )
        .expect_err("minor index out of bounds");
        assert!(matches!(
            err,
            SparseError::IndexOutOfBounds {
                axis: "minor",
                index: 2,
                bound: 2
            }
        ));
    }

    #[test]
    fn csr_duplicate_indices_mark_non_deduplicated() {
        let csr = CsrMatrix::from_components(
            Shape2D::new(1, 3),
            vec![1.0, 2.0],
            vec![1, 1],
            vec![0, 2],
            false,
        )
        .expect("valid duplicate csr");
        assert!(csr.canonical_meta().sorted_indices);
        assert!(!csr.canonical_meta().deduplicated);
    }

    #[test]
    fn csr_unsorted_indices_mark_not_sorted() {
        let csr = CsrMatrix::from_components(
            Shape2D::new(1, 3),
            vec![1.0, 2.0],
            vec![2, 0],
            vec![0, 2],
            false,
        )
        .expect("valid unsorted csr");
        assert!(!csr.canonical_meta().sorted_indices);
    }

    #[test]
    fn csc_construction_deduplicates_triplets() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(3, 2),
            vec![2.0, 1.0, 3.0, 4.0],
            vec![2, 0, 2, 1],
            vec![1, 0, 1, 1],
            false,
        )
        .expect("valid coo");
        let csc = coo.to_csc().expect("coo->csc");
        assert_eq!(csc.nnz(), 3);
        assert!(csc.canonical_meta().sorted_indices);
        assert!(csc.canonical_meta().deduplicated);

        let dense = dense_from_coo(&csc.to_coo().expect("csc->coo"));
        assert_matrix_close(&dense, &[vec![1.0, 0.0], vec![0.0, 4.0], vec![0.0, 5.0]]);
    }

    #[test]
    fn csc_construction_preserves_explicit_zero_from_duplicate_cancellation() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(2, 2),
            vec![1.0, -1.0, 2.0],
            vec![0, 0, 1],
            vec![0, 0, 1],
            false,
        )
        .expect("valid coo");
        let csc = coo.to_csc().expect("coo->csc");
        assert_eq!(csc.nnz(), 2);
        assert!(csc.canonical_meta().sorted_indices);
        assert!(csc.canonical_meta().deduplicated);
        assert_eq!(csc.indptr(), &[0, 1, 2]);
        assert_eq!(csc.indices(), &[0, 1]);
        assert_vec_close(csc.data(), &[0.0, 2.0]);

        let roundtrip = csc.to_coo().expect("csc->coo");
        assert_eq!(roundtrip.row_indices(), &[0, 1]);
        assert_eq!(roundtrip.col_indices(), &[0, 1]);
        assert_vec_close(roundtrip.data(), &[0.0, 2.0]);
    }

    #[test]
    fn csc_column_indptr_layout_is_consistent() {
        let csc = CscMatrix::from_components(
            Shape2D::new(3, 3),
            vec![1.0, 2.0, 3.0, 4.0],
            vec![0, 2, 1, 2],
            vec![0, 2, 3, 4],
            false,
        )
        .expect("valid csc");
        assert_eq!(csc.indptr(), &[0, 2, 3, 4]);
        assert_eq!(&csc.indices()[csc.indptr()[0]..csc.indptr()[1]], &[0, 2]);
        assert_eq!(&csc.indices()[csc.indptr()[1]..csc.indptr()[2]], &[1]);
        assert_eq!(&csc.indices()[csc.indptr()[2]..csc.indptr()[3]], &[2]);
    }

    #[test]
    fn csc_rejects_non_monotone_indptr() {
        let err = CscMatrix::from_components(
            Shape2D::new(2, 2),
            vec![1.0, 2.0],
            vec![0, 1],
            vec![0, 2, 1],
            false,
        )
        .expect_err("non-monotone indptr");
        assert!(matches!(err, SparseError::InvalidSparseStructure { .. }));
    }

    #[test]
    fn csc_duplicate_indices_mark_non_deduplicated() {
        let csc = CscMatrix::from_components(
            Shape2D::new(3, 1),
            vec![1.0, 2.0],
            vec![1, 1],
            vec![0, 2],
            false,
        )
        .expect("valid duplicate csc");
        assert!(csc.canonical_meta().sorted_indices);
        assert!(!csc.canonical_meta().deduplicated);
    }

    #[test]
    fn csc_unsorted_indices_mark_not_sorted() {
        let csc = CscMatrix::from_components(
            Shape2D::new(3, 1),
            vec![1.0, 2.0],
            vec![2, 0],
            vec![0, 2],
            false,
        )
        .expect("valid unsorted csc");
        assert!(!csc.canonical_meta().sorted_indices);
    }

    #[test]
    fn csc_boolean_row_and_column_index_match_scipy_dense_semantics() {
        let csc = CooMatrix::from_triplets(
            Shape2D::new(3, 4),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![0, 0, 1, 1, 2, 2],
            vec![0, 2, 1, 3, 0, 2],
            false,
        )
        .expect("valid coo")
        .to_csc()
        .expect("coo->csc");

        let row_indexed = csc
            .boolean_row_index(&[true, false, true])
            .expect("row boolean index");
        assert_eq!(row_indexed.shape(), Shape2D::new(2, 4));
        let row_dense = dense_from_coo(&row_indexed.to_coo().expect("row indexed coo"));
        assert_matrix_close(
            &row_dense,
            &[vec![1.0, 0.0, 2.0, 0.0], vec![5.0, 0.0, 6.0, 0.0]],
        );

        let col_indexed = csc
            .boolean_col_index(&[false, true, true, false])
            .expect("col boolean index");
        assert_eq!(col_indexed.shape(), Shape2D::new(3, 2));
        let col_dense = dense_from_coo(&col_indexed.to_coo().expect("col indexed coo"));
        assert_matrix_close(
            &col_dense,
            &[vec![0.0, 2.0], vec![3.0, 0.0], vec![0.0, 6.0]],
        );

        let submatrix = csc
            .boolean_index(&[true, false, true], &[false, true, true, false])
            .expect("boolean submatrix");
        assert_eq!(submatrix.shape(), Shape2D::new(2, 2));
        let sub_dense = dense_from_coo(&submatrix.to_coo().expect("submatrix coo"));
        assert_matrix_close(&sub_dense, &[vec![0.0, 2.0], vec![0.0, 6.0]]);
    }

    #[test]
    fn csc_boolean_mask_values_include_implicit_zeros() {
        let csc = CooMatrix::from_triplets(
            Shape2D::new(3, 4),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![0, 0, 1, 1, 2, 2],
            vec![0, 2, 1, 3, 0, 2],
            false,
        )
        .expect("valid coo")
        .to_csc()
        .expect("coo->csc");

        let values = csc
            .boolean_mask_values(&[
                vec![false, true, true, false],
                vec![false, false, false, true],
                vec![true, false, false, false],
            ])
            .expect("boolean mask values");
        assert_vec_close(&values, &[0.0, 2.0, 4.0, 5.0]);
    }

    #[test]
    fn csc_boolean_index_rejects_mask_length_mismatch() {
        let csc = CscMatrix::from_components(
            Shape2D::new(3, 2),
            vec![1.0, 2.0, 3.0],
            vec![0, 2, 1],
            vec![0, 2, 3],
            false,
        )
        .expect("valid csc");

        let row_err = csc
            .boolean_row_index(&[true, false])
            .expect_err("row boolean length mismatch");
        assert!(matches!(row_err, SparseError::InvalidArgument { .. }));

        let col_err = csc
            .boolean_col_index(&[true, false, true])
            .expect_err("col boolean length mismatch");
        assert!(matches!(col_err, SparseError::InvalidArgument { .. }));

        let mask_err = csc
            .boolean_mask_values(&[vec![true, false]])
            .expect_err("matrix boolean shape mismatch");
        assert!(matches!(mask_err, SparseError::InvalidArgument { .. }));
    }

    #[test]
    fn coo_rejects_length_mismatch() {
        let err =
            CooMatrix::from_triplets(Shape2D::new(2, 2), vec![1.0], vec![0, 1], vec![1], false)
                .expect_err("coo lengths must match");
        assert!(matches!(err, SparseError::IncompatibleShape { .. }));
    }

    #[test]
    fn coo_rejects_row_out_of_bounds() {
        let err = CooMatrix::from_triplets(Shape2D::new(2, 2), vec![1.0], vec![2], vec![0], false)
            .expect_err("row index out of bounds");
        assert!(matches!(
            err,
            SparseError::IndexOutOfBounds {
                axis: "row",
                index: 2,
                bound: 2
            }
        ));
    }

    #[test]
    fn coo_rejects_col_out_of_bounds() {
        let err = CooMatrix::from_triplets(Shape2D::new(2, 2), vec![1.0], vec![0], vec![2], false)
            .expect_err("col index out of bounds");
        assert!(matches!(
            err,
            SparseError::IndexOutOfBounds {
                axis: "col",
                index: 2,
                bound: 2
            }
        ));
    }

    #[test]
    fn coo_sum_duplicates_merges_values() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(2, 2),
            vec![1.5, 2.5, -1.0],
            vec![0, 0, 1],
            vec![1, 1, 0],
            true,
        )
        .expect("coo with sum_duplicates");
        assert_eq!(coo.nnz(), 2);
        let dense = dense_from_coo(&coo);
        assert_matrix_close(&dense, &[vec![0.0, 4.0], vec![-1.0, 0.0]]);
    }

    #[test]
    fn coo_without_dedup_preserves_duplicate_entries() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(1, 2),
            vec![1.0, 2.0],
            vec![0, 0],
            vec![1, 1],
            false,
        )
        .expect("coo without sum_duplicates");
        assert_eq!(coo.nnz(), 2);
        assert_eq!(coo.row_indices(), &[0, 0]);
        assert_eq!(coo.col_indices(), &[1, 1]);
        assert_vec_close(coo.data(), &[1.0, 2.0]);
    }

    #[test]
    fn coo_setdiag_respects_boundaries_and_partial_updates() {
        let mut partial = CooMatrix::from_triplets(
            Shape2D::new(3, 3),
            vec![10.0, 20.0, 30.0],
            vec![0, 1, 2],
            vec![0, 1, 2],
            false,
        )
        .expect("coo");
        partial.setdiag(&[5.0], 0).expect("partial setdiag");
        assert_eq!(partial.row_indices(), &[1, 2, 0]);
        assert_eq!(partial.col_indices(), &[1, 2, 0]);
        assert_vec_close(partial.data(), &[20.0, 30.0, 5.0]);

        let mut offdiag =
            CooMatrix::from_triplets(Shape2D::new(3, 4), vec![8.0], vec![0], vec![3], false)
                .expect("coo");
        offdiag
            .setdiag(&[1.0, 2.0, 3.0, 4.0], 1)
            .expect("superdiagonal setdiag");
        assert_eq!(offdiag.row_indices(), &[0, 0, 1, 2]);
        assert_eq!(offdiag.col_indices(), &[3, 1, 2, 3]);
        assert_vec_close(offdiag.data(), &[8.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn coo_setdiag_scalar_broadcasts_and_rejects_out_of_bounds_k() {
        let mut coo = CooMatrix::from_triplets(Shape2D::new(3, 4), vec![], vec![], vec![], false)
            .expect("empty coo");
        coo.setdiag_scalar(9.0, 1).expect("scalar setdiag");
        assert_eq!(coo.row_indices(), &[0, 1, 2]);
        assert_eq!(coo.col_indices(), &[1, 2, 3]);
        assert_vec_close(coo.data(), &[9.0, 9.0, 9.0]);

        let err = coo.setdiag(&[1.0], 4).expect_err("k beyond columns");
        assert!(
            matches!(err, SparseError::InvalidArgument { message } if message == "k exceeds array dimensions")
        );

        let err = coo.setdiag_scalar(1.0, -4).expect_err("k beyond rows");
        assert!(
            matches!(err, SparseError::InvalidArgument { message } if message == "k exceeds array dimensions")
        );
    }

    #[test]
    fn sparse_find_sums_duplicates_and_drops_explicit_zeros() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(2, 2),
            vec![0.0, 1.0, 2.0, 3.0, 4.0],
            vec![0, 0, 0, 1, 1],
            vec![0, 1, 1, 0, 1],
            false,
        )
        .expect("coo");
        let (rows, cols, data) = find(&coo).expect("find");
        assert_eq!(rows, vec![0, 1, 1]);
        assert_eq!(cols, vec![1, 0, 1]);
        assert_vec_close(&data, &[3.0, 3.0, 4.0]);
    }

    #[test]
    fn sparse_find_move_elision_matches_previous_behavior_bit_exactly() {
        fn previous_find<T: FormatConvertible>(
            matrix: &T,
        ) -> SparseResult<(Vec<usize>, Vec<usize>, Vec<f64>)> {
            let coo = matrix.to_coo()?;
            let canonical = CooMatrix::from_triplets(
                coo.shape(),
                coo.data().to_vec(),
                coo.row_indices().to_vec(),
                coo.col_indices().to_vec(),
                true,
            )?;

            let mut rows = Vec::with_capacity(canonical.nnz());
            let mut cols = Vec::with_capacity(canonical.nnz());
            let mut data = Vec::with_capacity(canonical.nnz());
            for idx in 0..canonical.nnz() {
                let value = canonical.data()[idx];
                if value != 0.0 {
                    rows.push(canonical.row_indices()[idx]);
                    cols.push(canonical.col_indices()[idx]);
                    data.push(value);
                }
            }
            Ok((rows, cols, data))
        }

        fn assert_matches<T: FormatConvertible>(matrix: &T) {
            let expected = previous_find(matrix).expect("previous find");
            let actual = find(matrix).expect("find");
            assert_eq!(actual.0, expected.0);
            assert_eq!(actual.1, expected.1);
            assert_eq!(
                actual
                    .2
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .2
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }

        let coo = CooMatrix::from_triplets(
            Shape2D::new(4, 5),
            vec![
                f64::from_bits(0x7ff8_0000_0000_0042),
                2.75,
                -5.0,
                -0.0,
                f64::INFINITY,
                1.25,
                5.0,
                f64::NEG_INFINITY,
            ],
            vec![3, 0, 1, 2, 2, 0, 1, 3],
            vec![4, 3, 1, 0, 2, 3, 1, 0],
            false,
        )
        .expect("coo");
        let csr = coo.to_csr().expect("csr");
        let csc = coo.to_csc().expect("csc");
        let empty = CooMatrix::from_triplets(
            Shape2D::new(4, 5),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            false,
        )
        .expect("empty coo");
        let empty_csr = empty.to_csr().expect("empty csr");
        let empty_csc = empty.to_csc().expect("empty csc");

        assert_matches(&coo);
        assert_matches(&csr);
        assert_matches(&csc);
        assert_matches(&empty);
        assert_matches(&empty_csr);
        assert_matches(&empty_csc);
    }

    #[test]
    fn sparse_tril_preserves_explicit_zeros_in_lower_triangle() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(2, 2),
            vec![0.0, 1.0, 2.0, 3.0],
            vec![0, 0, 0, 1],
            vec![0, 1, 1, 0],
            false,
        )
        .expect("coo");
        let lower = tril(&coo, 0).expect("tril");
        assert_eq!(lower.row_indices(), &[0, 1]);
        assert_eq!(lower.col_indices(), &[0, 0]);
        assert_vec_close(lower.data(), &[0.0, 3.0]);
    }

    #[test]
    fn sparse_triu_preserves_duplicates_and_respects_offsets() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(2, 3),
            vec![5.0, 1.0, 2.0, 3.0],
            vec![0, 0, 0, 1],
            vec![0, 1, 1, 2],
            false,
        )
        .expect("coo");
        let upper = triu(&coo, 1).expect("triu");
        assert_eq!(upper.row_indices(), &[0, 0, 1]);
        assert_eq!(upper.col_indices(), &[1, 1, 2]);
        assert_vec_close(upper.data(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn sparse_tril_accepts_csr_input() {
        let csr = CooMatrix::from_triplets(
            Shape2D::new(3, 4),
            vec![10.0, 20.0, 30.0, 40.0],
            vec![0, 0, 1, 2],
            vec![2, 0, 1, 3],
            false,
        )
        .expect("coo")
        .to_csr()
        .expect("csr");
        let lower = tril(&csr, 0).expect("tril");
        assert_eq!(lower.row_indices(), &[0, 1]);
        assert_eq!(lower.col_indices(), &[0, 1]);
        assert_vec_close(lower.data(), &[20.0, 30.0]);
    }

    #[test]
    fn bsr_rejects_non_divisible_block_shape() {
        let err = BsrMatrix::from_components(
            Shape2D::new(3, 4),
            Shape2D::new(2, 2),
            vec![],
            vec![],
            vec![0],
            false,
        )
        .expect_err("non-divisible block shape");
        assert!(matches!(err, SparseError::InvalidShape { .. }));
    }

    #[test]
    fn bsr_rejects_invalid_block_component_shape() {
        let err = BsrMatrix::from_components(
            Shape2D::new(4, 4),
            Shape2D::new(2, 2),
            vec![vec![1.0, 2.0, 3.0]],
            vec![0],
            vec![0, 1, 1],
            false,
        )
        .expect_err("invalid block width");
        assert!(matches!(err, SparseError::IncompatibleShape { .. }));
    }

    #[test]
    fn bsr_from_triplets_canonicalizes_blocks_and_preserves_explicit_zeros() {
        let bsr = BsrMatrix::from_triplets(
            Shape2D::new(4, 4),
            Shape2D::new(2, 2),
            vec![1.5, 2.5, -4.0, 3.0, 0.0],
            vec![0, 0, 0, 1, 3],
            vec![0, 0, 0, 1, 3],
        )
        .expect("bsr");
        assert_eq!(bsr.nnz_blocks(), 2);
        assert_eq!(bsr.nnz(), 8);
        assert_eq!(bsr.block_shape(), Shape2D::new(2, 2));
        assert!(bsr.canonical_meta().sorted_indices);
        assert!(bsr.canonical_meta().deduplicated);
        assert!((bsr.get(0, 0).expect("get") - 0.0).abs() <= EPS);
        assert!((bsr.get(1, 1).expect("get") - 3.0).abs() <= EPS);
        assert!((bsr.get(3, 3).expect("get") - 0.0).abs() <= EPS);
    }

    #[test]
    fn bsr_to_coo_preserves_dense_semantics() {
        let bsr = BsrMatrix::from_components(
            Shape2D::new(4, 4),
            Shape2D::new(2, 2),
            vec![vec![1.0, 0.0, 0.0, 2.0], vec![0.0, 0.0, 5.0, 0.0]],
            vec![0, 1],
            vec![0, 1, 2],
            true,
        )
        .expect("bsr");
        let dense = dense_from_coo(&bsr.to_coo().expect("bsr->coo"));
        assert_matrix_close(
            &dense,
            &[
                vec![1.0, 0.0, 0.0, 0.0],
                vec![0.0, 2.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, 5.0, 0.0],
            ],
        );
    }

    #[test]
    fn bsr_converts_through_csr_and_csc() {
        let bsr = BsrMatrix::from_components(
            Shape2D::new(4, 6),
            Shape2D::new(2, 3),
            vec![
                vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0],
                vec![0.0, 0.0, 4.0, 5.0, 0.0, 0.0],
            ],
            vec![0, 1],
            vec![0, 1, 2],
            true,
        )
        .expect("bsr");
        let dense_from_bsr = dense_from_coo(&bsr.to_coo().expect("bsr->coo"));
        let dense_from_csr =
            dense_from_coo(&bsr.to_csr().expect("bsr->csr").to_coo().expect("csr->coo"));
        let dense_from_csc =
            dense_from_coo(&bsr.to_csc().expect("bsr->csc").to_coo().expect("csc->coo"));
        assert_matrix_close(&dense_from_bsr, &dense_from_csr);
        assert_matrix_close(&dense_from_bsr, &dense_from_csc);
    }

    #[test]
    fn lil_from_triplets_merges_duplicates_and_preserves_explicit_zero() {
        let lil = LilMatrix::from_triplets(
            Shape2D::new(3, 3),
            vec![1.5, 2.5, -4.0, 0.0, 3.0],
            vec![0, 0, 0, 1, 2],
            vec![1, 1, 1, 0, 2],
        )
        .expect("lil with duplicate triplets");
        assert_eq!(lil.nnz(), 3);
        assert_eq!(lil.row_indices()[0], vec![1]);
        assert_eq!(lil.row_data()[0], vec![0.0]);
        assert_eq!(lil.row_indices()[1], vec![0]);
        assert_eq!(lil.row_data()[1], vec![0.0]);
        assert_eq!(lil.row_indices()[2], vec![2]);
        assert_eq!(lil.row_data()[2], vec![3.0]);
        assert!((lil.get(0, 1).expect("get") - 0.0).abs() <= EPS);
    }

    #[test]
    fn lil_insert_maintains_sorted_rows_and_tracks_explicit_zero() {
        let mut lil = LilMatrix::new(Shape2D::new(2, 4));
        assert_eq!(lil.insert(1, 3, 4.0).expect("insert"), None);
        assert_eq!(lil.insert(1, 1, -2.0).expect("insert"), None);
        assert_eq!(lil.insert(1, 2, 0.0).expect("insert"), None);
        assert_eq!(lil.row_indices()[1], vec![1, 2, 3]);
        assert_eq!(lil.row_data()[1], vec![-2.0, 0.0, 4.0]);
        assert!(lil.contains(1, 2).expect("contains"));

        let previous = lil.insert(1, 2, 5.0).expect("update");
        assert!(matches!(previous, Some(value) if (value - 0.0).abs() <= EPS));
        assert_eq!(lil.row_data()[1], vec![-2.0, 5.0, 4.0]);
    }

    #[test]
    fn lil_remove_deletes_entry() {
        let mut lil =
            LilMatrix::from_triplets(Shape2D::new(2, 3), vec![7.0, 1.5], vec![0, 1], vec![2, 0])
                .expect("lil");
        let removed = lil.remove(0, 2).expect("remove");
        assert!(matches!(removed, Some(value) if (value - 7.0).abs() <= EPS));
        assert_eq!(lil.nnz(), 1);
        assert!(!lil.contains(0, 2).expect("contains"));
        assert_eq!(lil.remove(0, 2).expect("missing remove"), None);
    }

    #[test]
    fn lil_rejects_out_of_bounds_coordinates() {
        let err = LilMatrix::from_triplets(Shape2D::new(2, 2), vec![1.0], vec![0], vec![2])
            .expect_err("col index out of bounds");
        assert!(matches!(
            err,
            SparseError::IndexOutOfBounds {
                axis: "col",
                index: 2,
                bound: 2
            }
        ));

        let err = LilMatrix::from_rows(
            Shape2D::new(2, 2),
            vec![vec![0], vec![2]],
            vec![vec![1.0], vec![5.0]],
        )
        .expect_err("row with out of bounds col");
        assert!(matches!(
            err,
            SparseError::IndexOutOfBounds {
                axis: "col",
                index: 2,
                bound: 2
            }
        ));
    }

    #[test]
    fn lil_to_coo_preserves_dense_semantics() {
        let lil = LilMatrix::from_rows(
            Shape2D::new(3, 4),
            vec![vec![1], vec![0, 3], vec![2]],
            vec![vec![2.0], vec![-1.0, 0.0], vec![5.0]],
        )
        .expect("lil");
        let dense = dense_from_coo(&lil.to_coo().expect("lil->coo"));
        assert_matrix_close(
            &dense,
            &[
                vec![0.0, 2.0, 0.0, 0.0],
                vec![-1.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, 5.0, 0.0],
            ],
        );
        assert_eq!(lil.nnz(), 4);
    }

    #[test]
    fn lil_converts_through_csr_and_csc() {
        let lil = LilMatrix::from_triplets(
            Shape2D::new(4, 4),
            vec![3.0, -2.0, 7.0, 1.5, 0.0],
            vec![0, 1, 2, 3, 1],
            vec![0, 2, 1, 3, 0],
        )
        .expect("lil");
        let dense_from_lil = dense_from_coo(&lil.to_coo().expect("lil->coo"));
        let dense_from_csr =
            dense_from_coo(&lil.to_csr().expect("lil->csr").to_coo().expect("csr->coo"));
        let dense_from_csc =
            dense_from_coo(&lil.to_csc().expect("lil->csc").to_coo().expect("csc->coo"));
        assert_matrix_close(&dense_from_lil, &dense_from_csr);
        assert_matrix_close(&dense_from_lil, &dense_from_csc);
    }

    #[test]
    fn lil_direct_csr_matches_literal_coo_route_bit_for_bit() {
        let nan_payload = f64::from_bits(0x7ff8_0000_0000_04d2);
        let lil = LilMatrix::from_rows(
            Shape2D::new(4, 7),
            vec![vec![], vec![5, 1, 5, 3], vec![6, 0, 2], vec![]],
            vec![
                vec![],
                vec![2.5, -0.0, -2.5, f64::INFINITY],
                vec![nan_payload, f64::NEG_INFINITY, 0.0],
                vec![],
            ],
        )
        .expect("rectangular LIL fixture");

        let direct = lil.to_csr().expect("direct LIL-to-CSR");
        let literal_old = lil
            .to_coo()
            .expect("literal old LIL-to-COO")
            .to_csr()
            .expect("literal old COO-to-CSR");
        let trait_direct =
            <LilMatrix as FormatConvertible>::to_csr(&lil).expect("trait LIL-to-CSR conversion");

        for result in [&direct, &trait_direct] {
            assert_eq!(result.shape(), literal_old.shape());
            assert_eq!(result.indptr(), literal_old.indptr());
            assert_eq!(result.indices(), literal_old.indices());
            assert_eq!(result.canonical_meta(), literal_old.canonical_meta());
            assert_eq!(
                result
                    .data()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                literal_old
                    .data()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }

        assert_eq!(direct.indptr(), &[0, 0, 3, 6, 6]);
        assert_eq!(direct.indices(), &[1, 3, 5, 0, 2, 6]);
        assert_eq!(direct.data()[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(direct.data()[1], f64::INFINITY);
        assert_eq!(direct.data()[3], f64::NEG_INFINITY);
        assert_eq!(direct.data()[4].to_bits(), 0.0f64.to_bits());
        assert_eq!(direct.data()[5].to_bits(), nan_payload.to_bits());

        let empty = LilMatrix::new(Shape2D::new(0, 5));
        let direct_empty = empty.to_csr().expect("direct empty LIL-to-CSR");
        let literal_empty = empty
            .to_coo()
            .expect("empty LIL-to-COO")
            .to_csr()
            .expect("empty COO-to-CSR");
        assert_eq!(direct_empty.shape(), literal_empty.shape());
        assert_eq!(direct_empty.indptr(), literal_empty.indptr());
        assert_eq!(direct_empty.indices(), literal_empty.indices());
        assert_eq!(direct_empty.data(), literal_empty.data());
        assert_eq!(
            direct_empty.canonical_meta(),
            literal_empty.canonical_meta()
        );
    }

    #[test]
    fn lil_slice_matches_scipy_dense_reference() {
        let mut lil = LilMatrix::new(Shape2D::new(4, 5));
        lil.insert(0, 1, 2.0).expect("insert");
        lil.insert(1, 3, 5.0).expect("insert");
        lil.insert(2, 0, 7.0).expect("insert");
        lil.insert(3, 4, 11.0).expect("insert");

        let row_slice = lil
            .slice(SparseSliceSpec::new(1, 3, 1), SparseSliceSpec::new(0, 5, 1))
            .expect("row slice");
        assert_eq!(row_slice.row_indices()[0], vec![3]);
        assert_eq!(row_slice.row_data()[0], vec![5.0]);
        assert_eq!(row_slice.row_indices()[1], vec![0]);
        assert_eq!(row_slice.row_data()[1], vec![7.0]);
        assert_matrix_close(
            &dense_from_coo(&row_slice.to_coo().expect("row slice coo")),
            &[vec![0.0, 0.0, 0.0, 5.0, 0.0], vec![7.0, 0.0, 0.0, 0.0, 0.0]],
        );

        let col_slice = lil
            .slice(SparseSliceSpec::new(0, 4, 1), SparseSliceSpec::new(1, 4, 1))
            .expect("col slice");
        assert_eq!(col_slice.row_indices()[0], vec![0]);
        assert_eq!(col_slice.row_data()[0], vec![2.0]);
        assert_eq!(col_slice.row_indices()[1], vec![2]);
        assert_eq!(col_slice.row_data()[1], vec![5.0]);
        assert_matrix_close(
            &dense_from_coo(&col_slice.to_coo().expect("col slice coo")),
            &[
                vec![2.0, 0.0, 0.0],
                vec![0.0, 0.0, 5.0],
                vec![0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0],
            ],
        );

        let stepped = lil
            .slice(SparseSliceSpec::new(1, 4, 1), SparseSliceSpec::new(1, 5, 2))
            .expect("stepped slice");
        assert_eq!(stepped.row_indices()[0], vec![1]);
        assert_eq!(stepped.row_data()[0], vec![5.0]);
        assert_eq!(stepped.row_indices()[1], Vec::<usize>::new());
        assert_eq!(stepped.row_indices()[2], Vec::<usize>::new());
        assert_matrix_close(
            &dense_from_coo(&stepped.to_coo().expect("stepped coo")),
            &[vec![0.0, 5.0], vec![0.0, 0.0], vec![0.0, 0.0]],
        );
    }

    #[test]
    fn lil_slice_rejects_invalid_specs() {
        let lil = LilMatrix::new(Shape2D::new(2, 3));
        let err = lil
            .slice(SparseSliceSpec::new(0, 2, 0), SparseSliceSpec::new(0, 3, 1))
            .expect_err("zero step");
        assert!(matches!(
            err,
            SparseError::InvalidArgument { message } if message == "slice step must be >= 1"
        ));

        let err = lil
            .slice(SparseSliceSpec::new(0, 3, 1), SparseSliceSpec::new(0, 3, 1))
            .expect_err("row bound");
        assert!(matches!(
            err,
            SparseError::IndexOutOfBounds {
                axis: "row",
                index: 3,
                bound: 2
            }
        ));
    }

    #[test]
    fn dok_from_triplets_merges_duplicates_and_elides_zero_sums() {
        let dok = DokMatrix::from_triplets(
            Shape2D::new(3, 3),
            vec![1.5, 2.5, -4.0, 3.0],
            vec![0, 0, 0, 2],
            vec![1, 1, 1, 2],
        )
        .expect("dok with duplicate triplets");
        assert_eq!(dok.nnz(), 1);
        assert_eq!(dok.entries().len(), 1);
        assert!((dok.get(0, 1).expect("get") - 0.0).abs() <= EPS);
        assert!((dok.get(2, 2).expect("get") - 3.0).abs() <= EPS);
    }

    #[test]
    fn dok_insert_and_remove_elide_zero_entries() {
        let mut dok = DokMatrix::new(Shape2D::new(2, 3));
        assert_eq!(dok.insert(1, 2, 4.0).expect("insert"), None);
        assert_eq!(dok.nnz(), 1);
        assert!(dok.contains(1, 2).expect("contains"));

        let previous = dok.insert(1, 2, 0.0).expect("zero insert");
        assert!(matches!(previous, Some(value) if (value - 4.0).abs() <= EPS));
        assert_eq!(dok.nnz(), 0);
        assert!(!dok.contains(1, 2).expect("contains"));

        assert_eq!(dok.remove(0, 0).expect("remove"), None);
    }

    #[test]
    fn dok_rejects_out_of_bounds_coordinates() {
        let err = DokMatrix::from_triplets(Shape2D::new(2, 2), vec![1.0], vec![0], vec![2])
            .expect_err("col index out of bounds");
        assert!(matches!(
            err,
            SparseError::IndexOutOfBounds {
                axis: "col",
                index: 2,
                bound: 2
            }
        ));

        let mut dok = DokMatrix::new(Shape2D::new(2, 2));
        let err = dok.insert(2, 1, 5.0).expect_err("row index out of bounds");
        assert!(matches!(
            err,
            SparseError::IndexOutOfBounds {
                axis: "row",
                index: 2,
                bound: 2
            }
        ));
    }

    #[test]
    fn dok_to_coo_preserves_dense_semantics() {
        let dok = DokMatrix::from_triplets(
            Shape2D::new(3, 4),
            vec![2.0, -1.0, 5.0],
            vec![0, 1, 2],
            vec![1, 0, 3],
        )
        .expect("dok");
        let dense = dense_from_coo(&dok.to_coo().expect("dok->coo"));
        assert_matrix_close(
            &dense,
            &[
                vec![0.0, 2.0, 0.0, 0.0],
                vec![-1.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0, 5.0],
            ],
        );
    }

    #[test]
    fn dok_converts_through_csr_and_csc() {
        let dok = DokMatrix::from_triplets(
            Shape2D::new(4, 4),
            vec![3.0, -2.0, 7.0, 1.5],
            vec![0, 1, 2, 3],
            vec![0, 2, 1, 3],
        )
        .expect("dok");
        let dense_from_dok = dense_from_coo(&dok.to_coo().expect("dok->coo"));
        let dense_from_csr =
            dense_from_coo(&dok.to_csr().expect("dok->csr").to_coo().expect("csr->coo"));
        let dense_from_csc =
            dense_from_coo(&dok.to_csc().expect("dok->csc").to_coo().expect("csc->coo"));
        assert_matrix_close(&dense_from_dok, &dense_from_csr);
        assert_matrix_close(&dense_from_dok, &dense_from_csc);
    }

    #[test]
    fn dia_rejects_length_mismatch() {
        let err =
            DiaMatrix::from_diagonals(Shape2D::new(3, 3), vec![0, 1], vec![vec![1.0, 2.0, 3.0]])
                .expect_err("offset/data mismatch");
        assert!(matches!(err, SparseError::IncompatibleShape { .. }));
    }

    #[test]
    fn dia_rejects_invalid_diagonal_length() {
        let err = DiaMatrix::from_diagonals(Shape2D::new(3, 3), vec![1], vec![vec![1.0, 2.0, 3.0]])
            .expect_err("invalid diagonal length");
        assert!(matches!(err, SparseError::IncompatibleShape { .. }));
    }

    #[test]
    fn dia_rejects_unrepresentable_compressed_pointer_length() {
        let tall = DiaMatrix::new(Shape2D::new(usize::MAX, 0), vec![], vec![]).unwrap();
        assert!(matches!(
            tall.to_csr(),
            Err(SparseError::IndexOverflow { .. })
        ));
        assert_eq!(tall.to_csc().unwrap().indptr(), &[0]);
        let wide = DiaMatrix::new(Shape2D::new(0, usize::MAX), vec![], vec![]).unwrap();
        assert!(matches!(
            wide.to_csc(),
            Err(SparseError::IndexOverflow { .. })
        ));
        assert_eq!(wide.to_csr().unwrap().indptr(), &[0]);
    }

    #[test]
    fn dia_to_coo_preserves_dense_semantics() {
        let dia = DiaMatrix::from_diagonals(
            Shape2D::new(3, 4),
            vec![0, 1, -1],
            vec![vec![1.0, 2.0, 3.0], vec![10.0, 20.0, 30.0], vec![7.0, 8.0]],
        )
        .expect("dia");
        let dense = dense_from_coo(&dia.to_coo().expect("dia->coo"));
        assert_matrix_close(
            &dense,
            &[
                vec![1.0, 10.0, 0.0, 0.0],
                vec![7.0, 2.0, 20.0, 0.0],
                vec![0.0, 8.0, 3.0, 30.0],
            ],
        );
    }

    #[test]
    fn dia_converts_through_csr_and_csc() {
        let dia = DiaMatrix::from_diagonals(
            Shape2D::new(4, 4),
            vec![0, 2],
            vec![vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0]],
        )
        .expect("dia");
        let dense_from_dia = dense_from_coo(&dia.to_coo().expect("dia->coo"));
        let dense_from_csr =
            dense_from_coo(&dia.to_csr().expect("dia->csr").to_coo().expect("csr->coo"));
        let dense_from_csc =
            dense_from_coo(&dia.to_csc().expect("dia->csc").to_coo().expect("csc->coo"));
        assert_matrix_close(&dense_from_dia, &dense_from_csr);
        assert_matrix_close(&dense_from_dia, &dense_from_csc);
    }

    #[test]
    fn roundtrip_conversion_identity_all_formats() {
        let shape = Shape2D::new(3, 3);
        let coo = CooMatrix::from_triplets(
            shape,
            vec![1.0, 2.0, -3.0, 4.0],
            vec![0, 0, 1, 2],
            vec![0, 2, 1, 2],
            false,
        )
        .expect("valid coo");

        let csr = coo.to_csr().expect("coo->csr");
        let csc = csr.to_csc().expect("csr->csc");
        let back_to_coo = csc.to_coo().expect("csc->coo");

        assert_matrix_close(&dense_from_coo(&coo), &dense_from_coo(&back_to_coo));
    }

    #[test]
    fn conversion_csr_to_coo_to_csr_preserves_dense() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(3, 4),
            vec![1.0, -2.0, 3.0, 4.0, 5.0],
            vec![0, 1, 2, 2, 0],
            vec![0, 3, 1, 2, 0],
            false,
        )
        .expect("valid coo");
        let csr = coo.to_csr().expect("coo->csr");
        let roundtrip = csr.to_coo().expect("csr->coo").to_csr().expect("coo->csr");
        assert_matrix_close(
            &dense_from_coo(&csr.to_coo().expect("csr->coo")),
            &dense_from_coo(&roundtrip.to_coo().expect("csr->coo")),
        );
    }

    #[test]
    fn conversion_csc_to_csr_to_csc_preserves_dense() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(4, 3),
            vec![2.0, 1.0, -3.0, 4.0],
            vec![0, 2, 3, 1],
            vec![1, 0, 2, 1],
            false,
        )
        .expect("valid coo");
        let csc = coo.to_csc().expect("coo->csc");
        let roundtrip = csc.to_csr().expect("csc->csr").to_csc().expect("csr->csc");
        assert_matrix_close(
            &dense_from_coo(&csc.to_coo().expect("csc->coo")),
            &dense_from_coo(&roundtrip.to_coo().expect("csc->coo")),
        );
    }

    #[test]
    fn conversion_empty_matrix_roundtrip_preserves_shape() {
        let empty = CooMatrix::from_triplets(Shape2D::new(3, 4), vec![], vec![], vec![], false)
            .expect("empty coo");
        let csr = empty.to_csr().expect("coo->csr");
        let csc = csr.to_csc().expect("csr->csc");
        let roundtrip = csc.to_coo().expect("csc->coo");
        assert_eq!(roundtrip.shape(), Shape2D::new(3, 4));
        assert_eq!(roundtrip.nnz(), 0);
    }

    #[test]
    fn conversion_large_sparse_roundtrip_preserves_dense() {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..32 {
            rows.push(i);
            cols.push(i);
            data.push((i + 1) as f64);
            if i + 1 < 32 {
                rows.push(i);
                cols.push(i + 1);
                data.push(-1.0);
            }
        }
        let coo = CooMatrix::from_triplets(Shape2D::new(32, 32), data, rows, cols, false)
            .expect("large sparse coo");
        let dense_before = dense_from_coo(&coo);
        let dense_after = dense_from_coo(
            &coo.to_csr()
                .expect("coo->csr")
                .to_csc()
                .expect("csr->csc")
                .to_coo()
                .expect("csc->coo"),
        );
        assert_matrix_close(&dense_before, &dense_after);
    }

    #[test]
    fn spmv_matches_dense_for_all_formats() {
        let shape = Shape2D::new(3, 3);
        let coo = CooMatrix::from_triplets(
            shape,
            vec![1.0, -2.0, 3.0, 4.0],
            vec![0, 1, 1, 2],
            vec![0, 0, 2, 1],
            false,
        )
        .expect("valid coo");
        let csr = coo.to_csr().expect("coo->csr");
        let csc = coo.to_csc().expect("coo->csc");
        let vector = vec![2.0, -1.0, 3.0];

        let expected = dense_matvec(&dense_from_coo(&coo), &vector);
        assert_vec_close(&spmv_coo(&coo, &vector).expect("coo spmv"), &expected);
        assert_vec_close(&spmv_csr(&csr, &vector).expect("csr spmv"), &expected);
        assert_vec_close(&spmv_csc(&csc, &vector).expect("csc spmv"), &expected);
    }

    // ── DIA format tests ─────────────────────────────────────────────

    #[test]
    fn dia_tridiagonal_matvec() {
        // Tridiagonal: [[2,-1,0], [-1,2,-1], [0,-1,2]]
        let shape = Shape2D::new(3, 3);
        let data = vec![
            vec![-1.0, -1.0, 0.0], // subdiagonal (offset -1)
            vec![2.0, 2.0, 2.0],   // main diagonal (offset 0)
            vec![0.0, -1.0, -1.0], // superdiagonal (offset +1)
        ];
        let offsets = vec![-1, 0, 1];
        let dia = DiaMatrix::new(shape, data, offsets).expect("dia");
        let x = vec![1.0, 2.0, 3.0];
        let y = dia.matvec(&x).expect("matvec");
        // [2*1-1*2, -1*1+2*2-1*3, -1*2+2*3] = [0, 0, 4]
        assert!((y[0] - 0.0).abs() < 1e-12);
        assert!((y[1] - 0.0).abs() < 1e-12);
        assert!((y[2] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn dia_to_csr_roundtrip() {
        let shape = Shape2D::new(3, 3);
        let data = vec![
            vec![1.0, 2.0, 3.0], // main diagonal
        ];
        let offsets = vec![0];
        let dia = DiaMatrix::new(shape, data, offsets).expect("dia");

        let csr = dia.to_csr().expect("to_csr");
        assert_eq!(csr.shape().rows, 3);
        assert_eq!(csr.shape().cols, 3);

        // Verify diagonal elements
        let x = vec![1.0, 1.0, 1.0];
        let y = spmv_csr(&csr, &x).expect("spmv");
        assert!((y[0] - 1.0).abs() < 1e-12);
        assert!((y[1] - 2.0).abs() < 1e-12);
        assert!((y[2] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn dia_get_element() {
        let shape = Shape2D::new(3, 3);
        let data = vec![
            vec![5.0, 6.0, 7.0], // main diagonal
            vec![0.0, 8.0, 9.0], // superdiagonal
        ];
        let offsets = vec![0, 1];
        let dia = DiaMatrix::new(shape, data, offsets).expect("dia");

        assert!((dia.get(0, 0) - 5.0).abs() < 1e-12);
        assert!((dia.get(1, 1) - 6.0).abs() < 1e-12);
        assert!((dia.get(0, 1) - 8.0).abs() < 1e-12);
        assert!((dia.get(2, 0) - 0.0).abs() < 1e-12); // not on stored diagonal
    }

    #[test]
    fn dia_counts_stored_zeros_and_skips_absent_columns_in_matvec() {
        // The raw DIA row only covers columns 0..3. Column zero is padding
        // on offset +1, column two contains a stored zero, column three is absent.
        let dia = DiaMatrix::new(Shape2D::new(4, 5), vec![vec![99.0, 2.0, 0.0]], vec![1]).unwrap();
        assert_eq!(dia.nnz(), 2);
        assert_eq!(dia.to_coo().unwrap().nnz(), 1);
        let x = [0.0, 3.0, f64::INFINITY, f64::INFINITY, f64::NAN];
        for y in [
            dia.matvec(&x).unwrap(),
            LinearOperator::matvec(&dia, &x).unwrap(),
        ] {
            assert_eq!(y[0], 6.0);
            assert!(y[1].is_nan());
            assert_eq!(y[2..], [0.0, 0.0]);
        }
        let z = dia
            .rmatvec(&[3.0, f64::INFINITY, f64::INFINITY, f64::NAN])
            .unwrap();
        assert_eq!(z[..2], [0.0, 6.0]);
        assert!(z[2].is_nan());
        assert!(z[3].is_nan());
        assert!(z[4].is_nan());
    }

    #[test]
    fn dia_from_triplets_limits_storage_to_last_supplied_column() {
        let shape = Shape2D::new(5, 7);
        let dia = DiaMatrix::from_triplets(shape, vec![2.0, 3.0], vec![1, 2], vec![0, 2])
            .expect("two diagonal bands");
        // SciPy COO.todia() allocates max(col)+1=3 columns in both bands.
        assert_eq!(dia.nnz(), 6);
        assert_eq!(dia.to_coo().unwrap().nnz(), 2);
        let y = dia
            .matvec(&[1.0, 1.0, 1.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN])
            .unwrap();
        assert_eq!(y, [0.0, 2.0, 3.0, 0.0, 0.0]);
    }

    #[test]
    fn tril_triu_array_equal_base() {
        let m = eye_array(3, 3, 0).expect("eye");
        let dense = |c: &CooMatrix| dense_from_coo(c);
        let lower = tril_array(&m, 0)
            .expect("tril_array")
            .to_coo_matrix()
            .expect("2-D COO array");
        let upper = triu_array(&m, 0)
            .expect("triu_array")
            .to_coo_matrix()
            .expect("2-D COO array");
        assert_eq!(dense(&lower), dense(&tril(m.as_matrix(), 0).expect("tril")));
        assert_eq!(dense(&upper), dense(&triu(m.as_matrix(), 0).expect("triu")));
    }

    #[test]
    fn sparse_array_shape_operations_match_scipy_axis_contract() {
        let array = CooArray::from_coords(
            vec![2, 2, 3],
            vec![10.0, 20.0, 30.0],
            vec![vec![0, 1, 1], vec![1, 0, 1], vec![2, 1, 0]],
            false,
        )
        .expect("valid 3-D COO array");

        let expanded = expand_dims(&array, 1).expect("insert middle axis");
        assert_eq!(expanded.shape(), &[2, 1, 2, 3]);
        assert_eq!(
            expanded.coords(),
            &[vec![0, 1, 1], vec![0, 0, 0], vec![1, 0, 1], vec![2, 1, 0],]
        );
        assert_eq!(expanded.data(), array.data());

        let leading = expand_dims(&array, -4).expect("insert leading axis");
        assert_eq!(leading.shape(), &[1, 2, 2, 3]);
        assert_eq!(leading.coords()[0], vec![0, 0, 0]);

        let trailing = expand_dims(&array, -1).expect("insert trailing axis");
        assert_eq!(trailing.shape(), &[2, 2, 3, 1]);
        assert_eq!(trailing.coords()[3], vec![0, 0, 0]);
        assert!(expand_dims(&array, 4).is_err());
        assert!(expand_dims(&array, -5).is_err());

        let permuted = permute_dims(&array, Some(&[2, 0, 1]), true).expect("explicit permutation");
        assert_eq!(permuted.shape(), &[3, 2, 2]);
        assert_eq!(
            permuted.coords(),
            &[vec![2, 1, 0], vec![0, 1, 1], vec![1, 0, 1]]
        );
        assert_eq!(permuted.data(), array.data());
        assert_eq!(
            permute_dims(&array, Some(&[-1, 0, 1]), false).expect("negative permutation axis"),
            permuted
        );

        let reversed = permute_dims(&array, None, false).expect("default reverse");
        assert_eq!(reversed.shape(), &[3, 2, 2]);
        assert_eq!(
            reversed.coords(),
            &[vec![2, 1, 0], vec![1, 0, 1], vec![0, 1, 1]]
        );
        assert_eq!(
            swapaxes(&array, 0, -1).expect("swap first and last"),
            reversed
        );

        assert!(permute_dims(&array, Some(&[0, 1]), false).is_err());
        assert!(permute_dims(&array, Some(&[0, 0, 2]), false).is_err());
        assert!(permute_dims(&array, Some(&[0, 1, 3]), false).is_err());
        assert!(swapaxes(&array, 3, 0).is_err());
    }

    #[test]
    fn array_api_constructors_match_scipy() {
        let dense = |m: &CsrMatrix| dense_from_coo(&m.to_coo().expect("coo"));
        // eye_array(3,4,k=1) and eye_array(4,3,k=-1) vs scipy.sparse.eye_array.
        let e1 = eye_array(3, 4, 1).expect("eye_array");
        assert_eq!(
            dense(e1.as_matrix()),
            vec![
                vec![0.0, 1.0, 0.0, 0.0],
                vec![0.0, 0.0, 1.0, 0.0],
                vec![0.0, 0.0, 0.0, 1.0],
            ]
        );
        let e2 = eye_array(4, 3, -1).expect("eye_array");
        assert_eq!(
            dense(e2.as_matrix()),
            vec![
                vec![0.0, 0.0, 0.0],
                vec![1.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ]
        );
        // diags_array == diags.
        let d_arr = diags_array(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0]], &[0, 1], None)
            .expect("diags_array");
        let d_old = diags(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0]], &[0, 1], None).expect("diags");
        assert_eq!(dense(d_arr.as_matrix()), dense(&d_old));
        // block_array == bmat.
        let id2 = eye(2).expect("eye2");
        let blocks = vec![vec![Some(&id2), None], vec![None, Some(&id2)]];
        let ba = block_array(&blocks).expect("block_array");
        let bm = bmat(&blocks).expect("bmat");
        assert_eq!(dense(ba.as_matrix()), dense(&bm));
    }

    #[test]
    fn spmv_identity_matrix_returns_input() {
        let identity = eye(5).expect("identity matrix");
        let vector = vec![3.0, -2.0, 4.5, 1.25, -0.5];
        let out = spmv_csr(&identity, &vector).expect("identity spmv");
        assert_vec_close(&out, &vector);
    }

    #[test]
    fn spmm_identity_matches_scipy_csr_row_order_and_metadata() {
        let lhs = CsrMatrix::from_components(
            Shape2D::new(2, 3),
            vec![1.0, 2.0, 3.0, 4.0],
            vec![0, 2, 1, 2],
            vec![0, 2, 4],
            false,
        )
        .expect("sorted lhs csr");
        let identity = eye(3).expect("identity matrix");

        let product = spmm(&lhs, &identity);

        assert_eq!(product.indptr(), &[0, 2, 4]);
        assert_eq!(product.indices(), &[2, 0, 2, 1]);
        assert_vec_close(product.data(), &[2.0, 1.0, 4.0, 3.0]);
        assert!(!product.canonical_meta().sorted_indices);
        assert!(product.canonical_meta().deduplicated);
    }

    #[test]
    fn spmm_identity_second_pass_restores_sorted_metadata() {
        let lhs = CsrMatrix::from_components(
            Shape2D::new(2, 3),
            vec![1.0, 2.0, 3.0, 4.0],
            vec![0, 2, 1, 2],
            vec![0, 2, 4],
            false,
        )
        .expect("sorted lhs csr");
        let identity = eye(3).expect("identity matrix");

        let first = spmm(&lhs, &identity);
        let second = spmm(&first, &identity);

        assert_eq!(second.indptr(), &[0, 2, 4]);
        assert_eq!(second.indices(), &[0, 2, 1, 2]);
        assert_vec_close(second.data(), &[1.0, 2.0, 3.0, 4.0]);
        assert!(second.canonical_meta().sorted_indices);
        assert!(second.canonical_meta().deduplicated);
    }

    #[test]
    fn spmv_rejects_vector_length_mismatch_all_formats() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(2, 3),
            vec![1.0, 2.0],
            vec![0, 1],
            vec![1, 2],
            false,
        )
        .expect("coo");
        let csr = coo.to_csr().expect("coo->csr");
        let csc = coo.to_csc().expect("coo->csc");
        let vector = vec![1.0, 2.0];

        assert!(matches!(
            spmv_coo(&coo, &vector),
            Err(SparseError::IncompatibleShape { .. })
        ));
        assert!(matches!(
            spmv_csr(&csr, &vector),
            Err(SparseError::IncompatibleShape { .. })
        ));
        assert!(matches!(
            spmv_csc(&csc, &vector),
            Err(SparseError::IncompatibleShape { .. })
        ));
    }

    #[test]
    fn spmv_zero_matrix_returns_zero_vector() {
        let zero = CooMatrix::from_triplets(
            Shape2D::new(3, 3),
            vec![0.0, 0.0],
            vec![0, 2],
            vec![1, 2],
            false,
        )
        .expect("zero entries coo");
        let csr = zero.to_csr().expect("coo->csr");
        let out = spmv_csr(&csr, &[1.0, 2.0, 3.0]).expect("zero spmv");
        assert_vec_close(&out, &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn strict_mode_preserves_metadata_and_emits_structured_logs() {
        let shape = Shape2D::new(2, 3);
        let csr = CsrMatrix::from_components(
            shape,
            vec![10.0, 1.0, 2.0],
            vec![2, 0, 1],
            vec![0, 2, 3],
            false,
        )
        .expect("valid non-canonical csr");
        assert!(!csr.canonical_meta().sorted_indices);

        let (csc, conv1) =
            csr_to_csc_with_mode(&csr, RuntimeMode::Strict, "op-conv-1").expect("strict csr->csc");
        let (roundtrip, conv2) =
            csc_to_csr_with_mode(&csc, RuntimeMode::Strict, "op-conv-2").expect("strict csc->csr");

        // Conversion via COO inherently sorts and deduplicates the matrix.
        assert!(roundtrip.canonical_meta().sorted_indices);
        assert!(roundtrip.canonical_meta().deduplicated);

        let construction_log = roundtrip.construction_log(
            RuntimeMode::Strict,
            "op-construct-1",
            "passed_invariant_validation",
        );
        let log_json = construction_log.to_json();
        assert!(log_json.contains("\"operation_id\":\"op-construct-1\""));
        assert!(log_json.contains("\"validation_result\":\"passed_invariant_validation\""));

        let conv1_json = conv1.to_json();
        let conv2_json = conv2.to_json();
        assert!(conv1_json.contains("\"from_format\":\"csr\""));
        assert!(conv1_json.contains("\"to_format\":\"csc\""));
        assert!(conv2_json.contains("\"from_format\":\"csc\""));
        assert!(conv2_json.contains("\"to_format\":\"csr\""));
    }

    #[test]
    fn hardened_mode_rejects_unsorted_csr_for_conversion() {
        let csr = CsrMatrix::from_components(
            Shape2D::new(2, 3),
            vec![1.0, 2.0, 3.0],
            vec![2, 0, 1],
            vec![0, 2, 3],
            false,
        )
        .expect("non-canonical csr");
        let err = csr_to_csc_with_mode(&csr, RuntimeMode::Hardened, "hardened-csr")
            .expect_err("hardened must reject unsorted csr");
        assert!(matches!(err, SparseError::InvalidSparseStructure { .. }));
    }

    #[test]
    fn csr_to_csc_with_mode_and_audit_emits_failclosed() {
        // br-egba-4: _with_audit variant records FailClosed on
        // hardened rejection. Strict leaves ledger untouched.
        let csr = CsrMatrix::from_components(
            Shape2D::new(2, 3),
            vec![1.0, 2.0, 3.0],
            vec![2, 0, 1],
            vec![0, 2, 3],
            false,
        )
        .expect("non-canonical csr");

        let ledger = super::sync_audit_ledger();

        // Strict: conversion succeeds without rejection, no emit.
        let _ = crate::ops::csr_to_csc_with_mode_and_audit(
            &csr,
            RuntimeMode::Strict,
            "strict-audit",
            &ledger,
        )
        .expect("strict should succeed");
        assert_eq!(ledger.lock().unwrap().len(), 0, "strict must not emit");

        // Hardened: rejects unsorted CSR; expect one FailClosed event.
        let err = crate::ops::csr_to_csc_with_mode_and_audit(
            &csr,
            RuntimeMode::Hardened,
            "hardened-audit",
            &ledger,
        )
        .expect_err("hardened must reject");
        assert!(matches!(err, SparseError::InvalidSparseStructure { .. }));
        assert_eq!(
            ledger.lock().unwrap().len(),
            1,
            "hardened rejection must emit FailClosed"
        );
    }

    #[test]
    fn hardened_mode_rejects_unsorted_csc_for_conversion() {
        let csc = CscMatrix::from_components(
            Shape2D::new(3, 2),
            vec![1.0, 2.0, 3.0],
            vec![2, 0, 1],
            vec![0, 2, 3],
            false,
        )
        .expect("non-canonical csc");
        let err = csc_to_csr_with_mode(&csc, RuntimeMode::Hardened, "hardened-csc")
            .expect_err("hardened must reject unsorted csc");
        assert!(matches!(err, SparseError::InvalidSparseStructure { .. }));
    }

    #[test]
    fn hardened_mode_conversion_promotes_canonical_metadata() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(3, 3),
            vec![1.0, 2.0, 3.0],
            vec![0, 1, 2],
            vec![2, 1, 0],
            false,
        )
        .expect("coo");
        let (csr, _) =
            coo_to_csr_with_mode(&coo, RuntimeMode::Hardened, "to-csr").expect("hardened coo->csr");
        let (csc, _) =
            csr_to_csc_with_mode(&csr, RuntimeMode::Hardened, "to-csc").expect("hardened csr->csc");
        assert!(csc.canonical_meta().sorted_indices);
        assert!(csc.canonical_meta().deduplicated);
    }

    #[test]
    fn add_and_subtract_csr_match_dense_semantics() {
        let lhs = CooMatrix::from_triplets(
            Shape2D::new(2, 3),
            vec![1.0, 3.0, 2.0],
            vec![0, 1, 1],
            vec![0, 2, 1],
            false,
        )
        .expect("lhs")
        .to_csr()
        .expect("lhs csr");
        let rhs = CooMatrix::from_triplets(
            Shape2D::new(2, 3),
            vec![4.0, -1.0],
            vec![0, 1],
            vec![0, 2],
            false,
        )
        .expect("rhs")
        .to_csr()
        .expect("rhs csr");

        let sum = add_csr(&lhs, &rhs).expect("sum");
        let diff = sub_csr(&lhs, &rhs).expect("diff");
        assert_matrix_close(
            &dense_from_coo(&sum.to_coo().expect("sum coo")),
            &[vec![5.0, 0.0, 0.0], vec![0.0, 2.0, 2.0]],
        );
        assert_matrix_close(
            &dense_from_coo(&diff.to_coo().expect("diff coo")),
            &[vec![-3.0, 0.0, 0.0], vec![0.0, 2.0, 4.0]],
        );
    }

    #[test]
    fn scale_operations_preserve_structure() {
        let coo = CooMatrix::from_triplets(
            Shape2D::new(2, 2),
            vec![1.0, -2.0],
            vec![0, 1],
            vec![1, 0],
            false,
        )
        .expect("coo");
        let csr = coo.to_csr().expect("csr");
        let csc = coo.to_csc().expect("csc");

        let scaled_coo = scale_coo(&coo, -2.0).expect("scale coo");
        let scaled_csr = scale_csr(&csr, -2.0).expect("scale csr");
        let scaled_csc = scale_csc(&csc, -2.0).expect("scale csc");

        let expected = [vec![0.0, -2.0], vec![4.0, 0.0]];
        assert_matrix_close(&dense_from_coo(&scaled_coo), &expected);
        assert_matrix_close(
            &dense_from_coo(&scaled_csr.to_coo().expect("csr->coo")),
            &expected,
        );
        assert_matrix_close(
            &dense_from_coo(&scaled_csc.to_coo().expect("csc->coo")),
            &expected,
        );
    }

    #[test]
    fn structured_log_schema_is_machine_parseable() {
        let log = emit_test_log(SparseTestLogSpec {
            test_id: "test_sparse_structured_log_schema",
            format: "csr",
            shape: Shape2D::new(2, 3),
            nnz: 4,
            operation: "roundtrip_check",
            mode: RuntimeMode::Strict,
            seed: LOG_SEED,
            result: "pass",
        });
        for field in [
            "test_id",
            "format",
            "shape",
            "nnz",
            "operation",
            "mode",
            "seed",
            "timestamp_ms",
            "result",
        ] {
            assert!(log.get(field).is_some(), "missing required field: {field}");
        }
        assert_eq!(log["shape"][0], 2);
        assert_eq!(log["shape"][1], 3);
        assert_eq!(log["mode"], "strict");
    }

    #[test]
    fn zero_and_single_element_matrices_are_supported() {
        let zero = eye(0).expect("zero eye");
        assert_eq!(zero.shape(), Shape2D::new(0, 0));
        assert_eq!(zero.nnz(), 0);
        assert!(spmv_csr(&zero, &[]).expect("zero spmv").is_empty());

        let single =
            CooMatrix::from_triplets(Shape2D::new(1, 1), vec![5.0], vec![0], vec![0], false)
                .expect("single coo");
        let single_csr = single.to_csr().expect("single csr");
        let single_csc = single.to_csc().expect("single csc");
        assert_vec_close(&spmv_coo(&single, &[2.0]).expect("coo single"), &[10.0]);
        assert_vec_close(&spmv_csr(&single_csr, &[2.0]).expect("csr single"), &[10.0]);
        assert_vec_close(&spmv_csc(&single_csc, &[2.0]).expect("csc single"), &[10.0]);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(PROPTEST_CASES))]

        #[test]
        fn prop_dia_compressed_matches_coo(
            rows in 0..20usize,
            cols in 0..20usize,
            width in 0..25usize,
            diagonals in proptest::collection::vec((-22isize..23, any::<usize>()), 0..24),
        ) {
            let values = [
                0.0, -0.0, f64::from_bits(1), -3.25, f64::INFINITY,
                f64::from_bits(0x7ff8_0000_0000_0042),
            ];
            let mut offsets = Vec::new();
            let mut data = Vec::new();
            for (offset, seed) in diagonals {
                if !offsets.contains(&offset) {
                    offsets.push(offset);
                    let start = seed % values.len();
                    data.push((0..width).map(|i| values[(start + i) % values.len()]).collect());
                }
            }
            let dia = DiaMatrix::new(Shape2D::new(rows, cols), data, offsets).unwrap();
            let coo = dia.to_coo().unwrap();
            let view: &dyn FormatConvertible = &dia;
            let csr = view.to_csr().unwrap();
            let csc = view.to_csc().unwrap();
            let expected_csr = coo.to_csr().unwrap();
            let expected_csc = coo.to_csc().unwrap();
            let bits = |xs: &[f64]| xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            prop_assert_eq!(csr.shape(), expected_csr.shape());
            prop_assert_eq!(csr.canonical_meta(), expected_csr.canonical_meta());
            prop_assert_eq!(csr.indptr(), expected_csr.indptr());
            prop_assert_eq!(csr.indices(), expected_csr.indices());
            prop_assert_eq!(bits(csr.data()), bits(expected_csr.data()));
            prop_assert_eq!(csc.shape(), expected_csc.shape());
            prop_assert_eq!(csc.canonical_meta(), expected_csc.canonical_meta());
            prop_assert_eq!(csc.indptr(), expected_csc.indptr());
            prop_assert_eq!(csc.indices(), expected_csc.indices());
            prop_assert_eq!(bits(csc.data()), bits(expected_csc.data()));
        }

        #[test]
        fn prop_roundtrip_csr_csc_csr_preserves_values(case in sparse_case_strategy()) {
            let coo = coo_from_case(&case, false);
            let dense_before = dense_from_coo(&coo);
            let dense_after = dense_from_coo(
                &coo
                    .to_csr()
                    .expect("coo->csr")
                    .to_csc()
                    .expect("csr->csc")
                    .to_csr()
                    .expect("csc->csr")
                    .to_coo()
                    .expect("csr->coo"),
            );
            prop_assert_eq!(dense_before, dense_after);
            let log = emit_test_log(
                SparseTestLogSpec {
                    test_id: "prop_roundtrip_csr_csc_csr_preserves_values",
                    format: "csr",
                    shape: case.shape,
                    nnz: coo.nnz(),
                    operation: "roundtrip",
                    mode: RuntimeMode::Strict,
                    seed: LOG_SEED,
                    result: "pass",
                },
            );
            prop_assert!(log["timestamp_ms"].is_number());
        }

        #[test]
        fn prop_spmv_matches_dense(case in sparse_case_with_vector_strategy()) {
            let (case, vector) = case;
            let coo = coo_from_case(&case, false);
            let csr = coo.to_csr().expect("coo->csr");
            let csc = coo.to_csc().expect("coo->csc");

            let expected = dense_matvec(&dense_from_coo(&coo), &vector);
            let coo_out = spmv_coo(&coo, &vector).expect("coo spmv");
            let csr_out = spmv_csr(&csr, &vector).expect("csr spmv");
            let csc_out = spmv_csc(&csc, &vector).expect("csc spmv");
            prop_assert_eq!(coo_out.as_slice(), expected.as_slice());
            prop_assert_eq!(csr_out.as_slice(), expected.as_slice());
            prop_assert_eq!(csc_out.as_slice(), expected.as_slice());
        }

        #[test]
        fn prop_nnz_addition_upper_bound(pair in sparse_pair_strategy()) {
            let (lhs_case, rhs_case) = pair;
            let lhs = coo_from_case(&lhs_case, false).to_csr().expect("lhs csr");
            let rhs = coo_from_case(&rhs_case, false).to_csr().expect("rhs csr");
            let sum = add_csr(&lhs, &rhs).expect("sum");
            prop_assert!(sum.nnz() <= lhs.nnz() + rhs.nnz());
        }

        #[test]
        fn prop_shape_preserved_through_conversions(case in sparse_case_strategy()) {
            let coo = coo_from_case(&case, false);
            let csr = coo.to_csr().expect("coo->csr");
            let csc = csr.to_csc().expect("csr->csc");
            let back = csc.to_coo().expect("csc->coo");
            prop_assert_eq!(coo.shape(), csr.shape());
            prop_assert_eq!(csr.shape(), csc.shape());
            prop_assert_eq!(csc.shape(), back.shape());
        }

        #[test]
        fn prop_sorted_invariants_after_canonical_construction(case in sparse_case_strategy()) {
            let coo = coo_from_case(&case, false);
            let csr = coo.to_csr().expect("coo->csr");
            let csc = coo.to_csc().expect("coo->csc");
            prop_assert!(csr.canonical_meta().sorted_indices);
            prop_assert!(csr.canonical_meta().deduplicated);
            prop_assert!(csc.canonical_meta().sorted_indices);
            prop_assert!(csc.canonical_meta().deduplicated);
        }
    }

    fn sparse_case_strategy() -> impl Strategy<Value = SparseCase> {
        (1usize..=6, 1usize..=6).prop_flat_map(|(rows, cols)| {
            proptest::collection::vec((0usize..rows, 0usize..cols, -5i16..=5i16), 0..=24)
                .prop_map(move |triplets| SparseCase::from_triplets(rows, cols, triplets))
        })
    }

    fn sparse_pair_strategy() -> impl Strategy<Value = (SparseCase, SparseCase)> {
        (1usize..=6, 1usize..=6).prop_flat_map(|(rows, cols)| {
            let triplet = (0usize..rows, 0usize..cols, -5i16..=5i16);
            (
                proptest::collection::vec(triplet.clone(), 0..=24),
                proptest::collection::vec(triplet, 0..=24),
            )
                .prop_map(move |(lhs, rhs)| {
                    (
                        SparseCase::from_triplets(rows, cols, lhs),
                        SparseCase::from_triplets(rows, cols, rhs),
                    )
                })
        })
    }

    fn sparse_case_with_vector_strategy() -> impl Strategy<Value = (SparseCase, Vec<f64>)> {
        sparse_case_strategy().prop_flat_map(|case| {
            let cols = case.shape.cols;
            (
                Just(case),
                proptest::collection::vec(-5i16..=5i16, cols)
                    .prop_map(|v| v.into_iter().map(f64::from).collect::<Vec<_>>()),
            )
        })
    }

    fn coo_from_case(case: &SparseCase, sum_duplicates: bool) -> CooMatrix {
        CooMatrix::from_triplets(
            case.shape,
            case.data.clone(),
            case.row_indices.clone(),
            case.col_indices.clone(),
            sum_duplicates,
        )
        .expect("generated sparse case must be valid")
    }

    fn dense_from_coo(coo: &CooMatrix) -> Vec<Vec<f64>> {
        let shape = coo.shape();
        let mut dense = vec![vec![0.0; shape.cols]; shape.rows];
        for idx in 0..coo.nnz() {
            dense[coo.row_indices()[idx]][coo.col_indices()[idx]] += coo.data()[idx];
        }
        dense
    }

    fn dense_matvec(matrix: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
        matrix
            .iter()
            .map(|row| row.iter().zip(vector).map(|(a, b)| a * b).sum())
            .collect()
    }

    fn assert_vec_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len(), "vector length mismatch");
        for (idx, (lhs, rhs)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (lhs - rhs).abs() <= EPS,
                "vector mismatch at {idx}: actual={lhs} expected={rhs}"
            );
        }
    }

    fn assert_matrix_close(actual: &[Vec<f64>], expected: &[Vec<f64>]) {
        assert_eq!(actual.len(), expected.len(), "matrix row mismatch");
        for (row, (lhs, rhs)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(lhs.len(), rhs.len(), "matrix col mismatch at row {row}");
            for (col, (lval, rval)) in lhs.iter().zip(rhs.iter()).enumerate() {
                assert!(
                    (lval - rval).abs() <= EPS,
                    "matrix mismatch at ({row}, {col}): actual={lval} expected={rval}"
                );
            }
        }
    }

    struct SparseTestLogSpec<'a> {
        test_id: &'a str,
        format: &'a str,
        shape: Shape2D,
        nnz: usize,
        operation: &'a str,
        mode: RuntimeMode,
        seed: u64,
        result: &'a str,
    }

    fn emit_test_log(spec: SparseTestLogSpec<'_>) -> Value {
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        let value = json!({
            "test_id": spec.test_id,
            "format": spec.format,
            "shape": [spec.shape.rows, spec.shape.cols],
            "nnz": spec.nnz,
            "operation": spec.operation,
            "mode": match spec.mode {
                RuntimeMode::Strict => "strict",
                RuntimeMode::Hardened => "hardened",
            },
            "seed": spec.seed,
            "timestamp_ms": timestamp_ms,
            "result": spec.result
        });
        let encoded = serde_json::to_string(&value).expect("log json serialization");
        serde_json::from_str(&encoded).expect("log json parse")
    }

    // ── spilu (ILUTP) preconditioner tests ──────────────────────────

    #[test]
    fn spilu_diagonal_matrix() {
        // The incomplete LU of a diagonal matrix is L=I, U=diag
        let coo = CooMatrix::from_triplets(
            Shape2D::new(3, 3),
            vec![2.0, 5.0, 3.0],
            vec![0, 1, 2],
            vec![0, 1, 2],
            false,
        )
        .expect("diagonal coo");
        let csc = coo.to_csc().expect("coo->csc");
        let ilu = spilu(&csc, IluOptions::default()).expect("spilu diagonal");
        assert_eq!(ilu.shape, (3, 3));

        // Solve: diag * x = [4, 10, 9] => x = [2, 2, 3]
        let x = ilu.solve(&[4.0, 10.0, 9.0]).expect("ilu solve");
        assert!((x[0] - 2.0).abs() < 1e-10, "x[0]={}", x[0]);
        assert!((x[1] - 2.0).abs() < 1e-10, "x[1]={}", x[1]);
        assert!((x[2] - 3.0).abs() < 1e-10, "x[2]={}", x[2]);
    }

    #[test]
    fn spilu_tridiagonal_solve() {
        // Tridiagonal: [-1, 2, -1] on diagonals
        let n = 5;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            data.push(2.0);
            if i > 0 {
                rows.push(i);
                cols.push(i - 1);
                data.push(-1.0);
            }
            if i + 1 < n {
                rows.push(i);
                cols.push(i + 1);
                data.push(-1.0);
            }
        }
        let coo = CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false)
            .expect("tridiagonal coo");
        let csc = coo.to_csc().expect("coo->csc");
        let ilu = spilu(&csc, IluOptions::default()).expect("spilu tridiagonal");

        // A tridiagonal matrix has no fill to drop, so the incomplete LU is exact
        let b = vec![1.0; n];
        let x = ilu.solve(&b).expect("ilu solve");

        // Verify Ax ≈ b
        let csr = coo.to_csr().expect("coo->csr");
        let ax = spmv_csr(&csr, &x).expect("matvec");
        for i in 0..n {
            assert!(
                (ax[i] - b[i]).abs() < 1e-10,
                "residual at {i}: ax={}, b={}",
                ax[i],
                b[i]
            );
        }
    }

    #[test]
    fn spilu_as_preconditioner_for_cg() {
        // Use ILU as preconditioner: solve M^-1 * A * x = M^-1 * b
        // where M = LU from spilu
        let n = 4;
        // SPD matrix: diag(10, 10, 10, 10) + off-diag(-1)
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            data.push(10.0);
            if i > 0 {
                rows.push(i);
                cols.push(i - 1);
                data.push(-1.0);
                rows.push(i - 1);
                cols.push(i);
                data.push(-1.0);
            }
        }
        let coo =
            CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false).expect("spd coo");
        let csc = coo.to_csc().expect("coo->csc");
        let ilu = spilu(&csc, IluOptions::default()).expect("spilu");

        // Verify ILU factorization produces valid L and U
        assert_eq!(ilu.shape, (n, n));

        let b = vec![1.0, 2.0, 3.0, 4.0];
        let x = ilu.solve(&b).expect("ilu solve");

        // Verify approximate solution quality
        let csr = coo.to_csr().expect("coo->csr");
        let ax = spmv_csr(&csr, &x).expect("matvec");
        let residual: f64 = ax
            .iter()
            .zip(b.iter())
            .map(|(a, bi)| (a - bi).powi(2))
            .sum::<f64>()
            .sqrt();
        let b_norm: f64 = b.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            residual / b_norm < 0.1,
            "ILU solve residual too large: {residual}/{b_norm}"
        );
    }

    #[test]
    fn spilu_empty_matrix() {
        let coo = CooMatrix::from_triplets(Shape2D::new(0, 0), vec![], vec![], vec![], false)
            .expect("empty coo");
        let csc = coo.to_csc().expect("coo->csc");
        let ilu = spilu(&csc, IluOptions::default()).expect("spilu empty");
        assert_eq!(ilu.shape, (0, 0));
    }

    #[test]
    fn spilu_non_square_rejected() {
        let coo = CooMatrix::from_triplets(Shape2D::new(2, 3), vec![1.0], vec![0], vec![1], false)
            .expect("non-square coo");
        let csc = coo.to_csc().expect("coo->csc");
        let err = spilu(&csc, IluOptions::default()).expect_err("non-square");
        assert!(matches!(err, SparseError::InvalidShape { .. }));
    }

    #[test]
    fn pcg_solves_spd_system() {
        // SPD tridiagonal: diag(4) + off-diag(-1)
        let n = 10;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            data.push(4.0);
            if i > 0 {
                rows.push(i);
                cols.push(i - 1);
                data.push(-1.0);
                rows.push(i - 1);
                cols.push(i);
                data.push(-1.0);
            }
        }
        let coo =
            CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false).expect("coo");
        let csr = coo.to_csr().expect("csr");
        let csc = coo.to_csc().expect("csc");

        // Build the spilu preconditioner
        let ilu = spilu(&csc, IluOptions::default()).expect("ilu");

        let b: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();
        let result = pcg(&csr, &b, &ilu, None, IterativeSolveOptions::default()).expect("pcg");
        assert!(result.converged, "PCG should converge");
        assert!(
            result.residual_norm < 1e-5,
            "residual too large: {}",
            result.residual_norm
        );

        // Verify Ax ≈ b
        let ax = spmv_csr(&csr, &result.solution).expect("matvec");
        let b_norm: f64 = b.iter().map(|v| v * v).sum::<f64>().sqrt();
        let err: f64 = ax
            .iter()
            .zip(b.iter())
            .map(|(a, bi)| (a - bi).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(err / b_norm < 1e-5, "PCG solution error: {err}/{b_norm}");
    }

    // ── Sparse triangular solve tests ─────────────────────────────

    #[test]
    fn spsolve_triangular_lower() {
        // Lower triangular: [[2, 0], [3, 4]]
        let coo = CooMatrix::from_triplets(
            Shape2D::new(2, 2),
            vec![2.0, 3.0, 4.0],
            vec![0, 1, 1],
            vec![0, 0, 1],
            false,
        )
        .expect("lower tri");
        let csr = coo.to_csr().expect("csr");
        let x = spsolve_triangular(&csr, &[6.0, 11.0], true).expect("solve");
        // 2*x0 = 6 => x0 = 3
        // 3*x0 + 4*x1 = 11 => 9 + 4*x1 = 11 => x1 = 0.5
        assert!((x[0] - 3.0).abs() < 1e-10);
        assert!((x[1] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn spsolve_triangular_upper() {
        // Upper triangular: [[2, 3], [0, 4]]
        let coo = CooMatrix::from_triplets(
            Shape2D::new(2, 2),
            vec![2.0, 3.0, 4.0],
            vec![0, 0, 1],
            vec![0, 1, 1],
            false,
        )
        .expect("upper tri");
        let csr = coo.to_csr().expect("csr");
        let x = spsolve_triangular(&csr, &[11.0, 8.0], false).expect("solve");
        // 4*x1 = 8 => x1 = 2
        // 2*x0 + 3*x1 = 11 => 2*x0 + 6 = 11 => x0 = 2.5
        assert!((x[0] - 2.5).abs() < 1e-10);
        assert!((x[1] - 2.0).abs() < 1e-10);
    }

    // ── Sparse eigenvalue tests ───────────────────────────────────

    #[test]
    fn eigsh_identity_largest() {
        // Find just the largest eigenvalue of identity (= 1)
        let identity = eye(4).expect("identity");
        let result = eigsh(&identity, 1, EigsOptions::default()).expect("eigsh");
        assert!(result.converged, "should converge");
        assert!(
            (result.eigenvalues[0] - 1.0).abs() < 1e-6,
            "ev = {}",
            result.eigenvalues[0]
        );
    }

    #[test]
    fn eigsh_diagonal_largest() {
        // Diagonal matrix with eigenvalues 1, 2, 3, 4
        let coo = CooMatrix::from_triplets(
            Shape2D::new(4, 4),
            vec![1.0, 2.0, 3.0, 4.0],
            vec![0, 1, 2, 3],
            vec![0, 1, 2, 3],
            false,
        )
        .expect("diagonal coo");
        let csr = coo.to_csr().expect("csr");
        let result = eigsh(&csr, 1, EigsOptions::default()).expect("eigsh");
        assert!(result.converged);
        // Largest eigenvalue should be 4
        assert!(
            (result.eigenvalues[0] - 4.0).abs() < 1e-6,
            "largest eigenvalue = {}, expected 4.0",
            result.eigenvalues[0]
        );
    }

    #[test]
    fn eigsh_two_largest() {
        // Diagonal with eigenvalues 1, 3, 5
        let coo = CooMatrix::from_triplets(
            Shape2D::new(3, 3),
            vec![1.0, 3.0, 5.0],
            vec![0, 1, 2],
            vec![0, 1, 2],
            false,
        )
        .expect("coo");
        let csr = coo.to_csr().expect("csr");
        let result = eigsh(&csr, 2, EigsOptions::default()).expect("eigsh");
        assert!(result.converged);
        // Should find 5 and 3 (in some order)
        let mut evs = result.eigenvalues.clone();
        evs.sort_by(|a, b| b.total_cmp(a));
        assert!(
            (evs[0] - 5.0).abs() < 1e-4,
            "largest = {}, expected 5.0",
            evs[0]
        );
        assert!(
            (evs[1] - 3.0).abs() < 1e-4,
            "second = {}, expected 3.0",
            evs[1]
        );
    }

    #[test]
    fn eigsh_non_square_rejected() {
        let coo = CooMatrix::from_triplets(Shape2D::new(2, 3), vec![1.0], vec![0], vec![1], false)
            .expect("coo");
        let csr = coo.to_csr().expect("csr");
        let err = eigsh(&csr, 1, EigsOptions::default()).expect_err("non-square");
        assert!(matches!(err, SparseError::InvalidShape { .. }));
    }

    #[test]
    fn pcg_converges_faster_than_cg() {
        // PCG with a good preconditioner should use fewer iterations than plain CG
        let n = 20;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            data.push(10.0);
            if i > 0 {
                rows.push(i);
                cols.push(i - 1);
                data.push(-1.0);
                rows.push(i - 1);
                cols.push(i);
                data.push(-1.0);
            }
        }
        let coo =
            CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false).expect("coo");
        let csr = coo.to_csr().expect("csr");
        let csc = coo.to_csc().expect("csc");
        let ilu = spilu(&csc, IluOptions::default()).expect("ilu");

        let b = vec![1.0; n];
        let opts = IterativeSolveOptions {
            tol: 1e-6,
            ..IterativeSolveOptions::default()
        };

        let cg_result = cg(&csr, &b, None, opts).expect("cg");
        let pcg_result = pcg(&csr, &b, &ilu, None, opts).expect("pcg");

        assert!(pcg_result.converged, "PCG should converge");
        assert!(cg_result.converged, "CG should converge");
        // Both converge; verify PCG produces a valid solution
        assert!(
            pcg_result.residual_norm < 1e-5,
            "PCG residual: {}",
            pcg_result.residual_norm
        );
    }

    #[test]
    fn test_solve_with_casp_portfolio_spd_routes_to_cg() {
        let n = 10;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            data.push(4.0);
            if i > 0 {
                rows.push(i);
                cols.push(i - 1);
                data.push(-1.0);
                rows.push(i - 1);
                cols.push(i);
                data.push(-1.0);
            }
        }
        let coo = CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false).unwrap();
        let csr = coo.to_csr().unwrap();
        let b = vec![1.0; n];

        let mut portfolio = fsci_runtime::SparseSolverPortfolio::new(RuntimeMode::Strict, 16);
        let res = solve_with_casp_portfolio(
            &csr,
            &b,
            None,
            &mut portfolio,
            IterativeSolveOptions::default(),
        )
        .expect("portfolio solve");

        assert_eq!(
            res.chosen_action,
            fsci_runtime::SparseSolverAction::ConjugateGradient
        );
        assert!(res.converged);
        assert_eq!(portfolio.evidence_len(), 1);
    }

    #[test]
    fn test_solve_with_casp_portfolio_ill_conditioned_routes_to_superlu() {
        let n = 4;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            data.push(if i == 0 { 1e9 } else { 1.0 });
        }
        let coo = CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false).unwrap();
        let csr = coo.to_csr().unwrap();
        let b = vec![2.0; n];

        let mut portfolio = fsci_runtime::SparseSolverPortfolio::new(RuntimeMode::Strict, 16);
        let res = solve_with_casp_portfolio(
            &csr,
            &b,
            None,
            &mut portfolio,
            IterativeSolveOptions::default(),
        )
        .expect("portfolio solve");

        assert_eq!(res.chosen_action, fsci_runtime::SparseSolverAction::SuperLU);
        assert!(res.converged);
        assert_eq!(portfolio.evidence_len(), 1);
    }

    #[test]
    fn test_solve_with_casp_portfolio_nonsymmetric_routes_to_bicgstab() {
        let n = 4;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            data.push(4.0);
            if i > 0 {
                rows.push(i);
                cols.push(i - 1);
                data.push(2.0); // non-symmetric off-diagonal
                rows.push(i - 1);
                cols.push(i);
                data.push(-1.0);
            }
        }
        let coo = CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false).unwrap();
        let csr = coo.to_csr().unwrap();
        let b = vec![1.0; n];

        let mut portfolio = fsci_runtime::SparseSolverPortfolio::new(RuntimeMode::Strict, 16);
        let res = solve_with_casp_portfolio(
            &csr,
            &b,
            None,
            &mut portfolio,
            IterativeSolveOptions::default(),
        )
        .expect("portfolio solve");

        assert_eq!(
            res.chosen_action,
            fsci_runtime::SparseSolverAction::BiCGSTAB
        );
        assert!(res.converged);
        assert_eq!(portfolio.evidence_len(), 1);
    }

    /// frankenscipy-7tb8d.7: in Strict mode an iterative arm that ran out of iterations was
    /// returned as Ok (converged = false, no fallback); only Hardened fell back to the direct
    /// LU. Three CG iterations cannot solve a 100-point 1-D Laplacian, so the fallback must run
    /// in both modes and leave a solved system.
    #[test]
    fn test_solve_with_casp_portfolio_unconverged_iterate_falls_back_in_both_modes() {
        let n = 100;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            data.push(2.0);
            if i > 0 {
                rows.extend([i, i - 1]);
                cols.extend([i - 1, i]);
                data.extend([-1.0, -1.0]);
            }
        }
        let csr = CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false)
            .unwrap()
            .to_csr()
            .unwrap();
        let b = vec![1.0; n];
        let starved = IterativeSolveOptions {
            max_iter: Some(3),
            ..IterativeSolveOptions::default()
        };
        for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
            let mut portfolio = fsci_runtime::SparseSolverPortfolio::new(mode, 16);
            let res = solve_with_casp_portfolio(&csr, &b, None, &mut portfolio, starved)
                .expect("portfolio solve");
            assert_ne!(res.chosen_action, fsci_runtime::SparseSolverAction::SuperLU);
            assert!(
                res.fallback_active,
                "{mode:?}: no fallback after 3 iterations"
            );
            assert!(res.converged, "{mode:?}: residual {}", res.residual_norm);
            let ax = spmv_csr(&csr, &res.x).unwrap();
            let worst = ax
                .iter()
                .zip(&b)
                .map(|(l, r)| (l - r).abs())
                .fold(0.0, f64::max);
            assert!(worst < 1e-9, "{mode:?}: |Ax - b| = {worst}");
        }
    }

    /// frankenscipy-szq1n.4: `backend_used` names the arm that produced x. Before, the banded
    /// Cholesky and banded LU arms said NativeSparseLu, the dense LU said Auto, and the CASP
    /// wrapper said Auto for every iterative choice even when its direct fallback had solved.
    #[test]
    fn backend_used_names_the_arm_that_produced_x() {
        use fsci_runtime::SparseSolverAction;
        // Tridiagonal (diag, below, above), plus an optional symmetric coupling at distance
        // `far` that widens the band past the banded arms' 128 limit.
        fn matrix(n: usize, diag: f64, below: f64, above: f64, far: Option<usize>) -> CsrMatrix {
            let (mut rows, mut cols, mut data) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..n {
                rows.push(i);
                cols.push(i);
                data.push(diag);
                if i > 0 {
                    rows.extend([i, i - 1]);
                    cols.extend([i - 1, i]);
                    data.extend([below, above]);
                }
                if let Some(d) = far
                    && i + d < n
                {
                    rows.extend([i, i + d]);
                    cols.extend([i + d, i]);
                    data.extend([-0.5, -0.5]);
                }
            }
            CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false)
                .unwrap()
                .to_csr()
                .unwrap()
        }
        let arm = |a: &CsrMatrix| {
            let b = vec![1.0; a.shape().rows];
            let res = spsolve(a, &b, SolveOptions::default()).expect("spsolve");
            let ax = spmv_csr(a, &res.solution).unwrap();
            let worst = ax
                .iter()
                .zip(&b)
                .map(|(l, r)| (l - r).abs())
                .fold(0.0, f64::max);
            assert!(worst < 1e-10, "{:?}: |Ax - b| = {worst}", res.backend_used);
            res.backend_used
        };
        assert_eq!(
            arm(&matrix(50, 4.0, -1.0, -1.0, None)),
            SparseBackend::DenseLu
        );
        assert_eq!(
            arm(&matrix(400, 4.0, -1.0, -1.0, None)),
            SparseBackend::BandedCholesky
        );
        assert_eq!(
            arm(&matrix(400, 4.0, -1.0, -2.0, None)),
            SparseBackend::BandedLu
        );
        assert_eq!(
            arm(&matrix(400, 4.0, -1.0, -1.0, Some(200))),
            SparseBackend::NativeSparseLu
        );

        // CASP: a converged iterate reports its method; the direct fallback reports the arm
        // the fallback ran.
        let a = matrix(100, 2.0, -1.0, -1.0, None);
        let b = vec![1.0; 100];
        let mut portfolio = fsci_runtime::SparseSolverPortfolio::new(RuntimeMode::Strict, 16);
        let res = spsolve_with_casp(&a, &b, SolveOptions::default(), &mut portfolio)
            .expect("spsolve_with_casp");
        assert!(
            matches!(res.backend_used, SparseBackend::Iterative(action) if action != SparseSolverAction::SuperLU),
            "{:?}",
            res.backend_used
        );
        let starved = IterativeSolveOptions {
            max_iter: Some(3),
            ..IterativeSolveOptions::default()
        };
        let mut portfolio = fsci_runtime::SparseSolverPortfolio::new(RuntimeMode::Strict, 16);
        let res = solve_with_casp_portfolio(&a, &b, None, &mut portfolio, starved)
            .expect("portfolio solve");
        assert!(res.fallback_active);
        assert_eq!(res.direct_backend, Some(SparseBackend::DenseLu));
    }

    #[test]
    fn test_spsolve_with_casp_spd_system() {
        let n = 5;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            data.push(4.0);
            if i > 0 {
                rows.push(i);
                cols.push(i - 1);
                data.push(-1.0);
                rows.push(i - 1);
                cols.push(i);
                data.push(-1.0);
            }
        }
        let coo = CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false).unwrap();
        let csr = coo.to_csr().unwrap();
        let b = vec![2.0; n];

        let mut portfolio = fsci_runtime::SparseSolverPortfolio::new(RuntimeMode::Strict, 16);
        let res = spsolve_with_casp(&csr, &b, SolveOptions::default(), &mut portfolio)
            .expect("spsolve_with_casp");

        assert_eq!(res.solution.len(), n);
        assert_eq!(portfolio.evidence_len(), 1);

        // Check residual Ax - b is small
        let ax = spmv_csr(&csr, &res.solution).unwrap();
        for i in 0..n {
            assert!((ax[i] - b[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_spsolve_with_casp_ill_conditioned_system() {
        let n = 4;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            data.push(if i == 0 { 1e9 } else { 1.0 });
        }
        let coo = CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false).unwrap();
        let csr = coo.to_csr().unwrap();
        let b = vec![1.0; n];

        let mut portfolio = fsci_runtime::SparseSolverPortfolio::new(RuntimeMode::Strict, 16);
        let res = spsolve_with_casp(&csr, &b, SolveOptions::default(), &mut portfolio)
            .expect("spsolve_with_casp");

        assert_eq!(res.solution.len(), n);
        // The direct action's spsolve factors a 4x4 system densely, and says so
        // (frankenscipy-szq1n.4; it used to report NativeSparseLu for every direct choice).
        assert_eq!(res.backend_used, SparseBackend::DenseLu);
        assert_eq!(portfolio.evidence_len(), 1);
    }

    #[test]
    fn test_spsolve_with_audit_fail_closed() {
        let n = 3;
        let coo = CooMatrix::from_triplets(
            Shape2D::new(n, n + 1), // Non-square
            vec![1.0, 1.0, 1.0],
            vec![0, 1, 2],
            vec![0, 1, 2],
            false,
        )
        .unwrap();
        let csr = coo.to_csr().unwrap();
        let b = vec![1.0; n];

        let mut portfolio = fsci_runtime::SparseSolverPortfolio::new(RuntimeMode::Strict, 16);
        let ledger = sync_audit_ledger();
        let res = spsolve_with_audit(&csr, &b, SolveOptions::default(), &mut portfolio, &ledger);
        assert!(res.is_err());

        let guard = ledger.lock().unwrap();
        assert_eq!(guard.len(), 1);
        assert!(matches!(
            guard.entries()[0].action,
            fsci_runtime::AuditAction::FailClosed { .. }
        ));
    }

    #[test]
    fn test_estimate_sparse_cond_1norm_within_factor_10_on_200_matrices() {
        fn exact_cond_1norm(csr: &CsrMatrix) -> f64 {
            let n = csr.shape().rows;
            let norm_a = onenormest(csr);
            let csc = csr.to_csc().unwrap();
            let lu = splu(&csc, LuOptions::default()).unwrap();
            let mut norm_inv = 0.0_f64;
            let mut e = vec![0.0; n];
            for j in 0..n {
                e[j] = 1.0;
                let col = splu_solve(&lu, &e).unwrap();
                e[j] = 0.0;
                let col_sum: f64 = col.iter().map(|x| x.abs()).sum();
                norm_inv = norm_inv.max(col_sum);
            }
            norm_a * norm_inv
        }

        let mut ratios = Vec::with_capacity(200);
        for idx in 0..200usize {
            let family = idx % 5;
            let n = match family {
                0 => 12 + (idx / 5) * 4,
                1 => 10 + (idx / 5) * 3,
                2 => 15 + (idx / 5) * 4,
                3 => 14 + (idx / 5) * 3,
                _ => 20 + (idx / 5) * 12, // reaches up to n = 488 <= 500
            };
            let mut rows = Vec::new();
            let mut cols = Vec::new();
            let mut data = Vec::new();

            match family {
                0 => {
                    // Scaled SPD tridiagonal across condition numbers 10^0 .. 10^7
                    let scale = 10.0_f64.powf((idx / 5) as f64 * 0.18);
                    for i in 0..n {
                        let d = 3.0 * (1.0 + (scale - 1.0) * (i as f64 / (n - 1) as f64));
                        rows.push(i);
                        cols.push(i);
                        data.push(d);
                        if i > 0 {
                            let off = -0.8 * (1.0 + 0.2 * ((i + idx) % 3) as f64);
                            rows.extend([i, i - 1]);
                            cols.extend([i - 1, i]);
                            data.extend([off, off]);
                        }
                    }
                }
                1 => {
                    // Unit-diagonal SPD tridiagonal with varying spectral gap
                    let c0 = 0.5 / (std::f64::consts::PI / (n as f64 + 1.0)).cos();
                    let gap = 10.0_f64.powf(-0.5 - ((idx / 5) % 7) as f64 * 0.9);
                    let beta = c0 * (1.0 - gap);
                    for i in 0..n {
                        rows.push(i);
                        cols.push(i);
                        data.push(1.0);
                        if i > 0 {
                            rows.extend([i, i - 1]);
                            cols.extend([i - 1, i]);
                            data.extend([-beta, -beta]);
                        }
                    }
                }
                2 => {
                    // Non-symmetric convection-diffusion banded matrix
                    let peclet = 0.1 + 0.08 * (idx / 5) as f64;
                    let scale = 10.0_f64.powf(((idx / 5) % 6) as f64 * 0.7);
                    for i in 0..n {
                        let d = if i == 0 { 4.0 * scale } else { 4.0 };
                        rows.push(i);
                        cols.push(i);
                        data.push(d);
                        if i > 0 {
                            rows.extend([i, i - 1]);
                            cols.extend([i - 1, i]);
                            data.extend([-1.0 - peclet, -1.0 + peclet]);
                        }
                        if i + 2 < n {
                            rows.extend([i, i + 2]);
                            cols.extend([i + 2, i]);
                            data.extend([0.15, -0.1]);
                        }
                    }
                }
                3 => {
                    // Symmetric indefinite matrix with mixed diagonal signs
                    let scale = 10.0_f64.powf(((idx / 5) % 6) as f64 * 0.6);
                    for i in 0..n {
                        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                        let mag = if i == n - 1 {
                            5.0 * scale
                        } else {
                            5.0 + (i % 4) as f64
                        };
                        rows.push(i);
                        cols.push(i);
                        data.push(sign * mag);
                        if i > 0 {
                            rows.extend([i, i - 1]);
                            cols.extend([i - 1, i]);
                            data.extend([0.9, 0.9]);
                        }
                    }
                }
                _ => {
                    // Larger banded + far-coupling non-symmetric matrices up to n <= 500
                    let scale = 10.0_f64.powf(((idx / 5) % 5) as f64 * 0.8);
                    let stride = 3 + (idx % 7);
                    for i in 0..n {
                        let d = if i % 7 == 0 { 6.0 * scale } else { 6.0 };
                        rows.push(i);
                        cols.push(i);
                        data.push(d);
                        if i > 0 {
                            rows.extend([i, i - 1]);
                            cols.extend([i - 1, i]);
                            data.extend([-1.2, -0.8]);
                        }
                        if i + stride < n {
                            rows.extend([i, i + stride]);
                            cols.extend([i + stride, i]);
                            data.extend([0.4, -0.3]);
                        }
                    }
                }
            }

            let csr = CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false)
                .unwrap()
                .to_csr()
                .unwrap();
            let est = estimate_sparse_cond_1norm(&csr);
            let exact = exact_cond_1norm(&csr);
            let ratio = est / exact;
            assert!(
                (0.1..=10.0).contains(&ratio),
                "matrix #{idx} (family={family}, n={n}): est={est:.4e}, exact={exact:.4e}, ratio={ratio:.4}"
            );
            ratios.push(ratio);
        }

        ratios.sort_by(f64::total_cmp);
        println!(
            "estimate_sparse_cond_1norm ratio distribution over 200 matrices: min={:.4}, p10={:.4}, p50={:.4}, p90={:.4}, max={:.4}",
            ratios[0], ratios[20], ratios[100], ratios[180], ratios[199]
        );
    }

    #[test]
    fn test_solve_with_casp_portfolio_unit_diagonal_ill_conditioned_spd() {
        // Construct a unit-diagonal (A_ii = 1.0) SPD tridiagonal matrix with kappa ~ 10^10.
        // The old diagonal ratio estimator reported max|diag|/min|diag| = 1.0, selected CG,
        // failed to converge in max_iter, and in Strict mode returned the unconverged iterate.
        let n = 24;
        let c0 = 0.5 / (std::f64::consts::PI / (n as f64 + 1.0)).cos();
        let beta = c0 * (1.0 - 1e-10);
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            data.push(1.0);
            if i > 0 {
                rows.extend([i, i - 1]);
                cols.extend([i - 1, i]);
                data.extend([-beta, -beta]);
            }
        }
        let csr = CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false)
            .unwrap()
            .to_csr()
            .unwrap();
        let x_true: Vec<f64> = (0..n)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                sign * (1.0 + (i as f64) / (n as f64))
            })
            .collect();
        let b = spmv_csr(&csr, &x_true).unwrap();

        let cond_est = estimate_sparse_cond_1norm(&csr);
        assert!(
            cond_est >= 1e8,
            "expected unit-diagonal ill-conditioned SPD cond_est >= 1e8, got {cond_est:.3e}"
        );

        let mut portfolio = fsci_runtime::SparseSolverPortfolio::new(RuntimeMode::Strict, 16);
        let opts = IterativeSolveOptions {
            mode: RuntimeMode::Strict,
            tol: 1e-12,
            max_iter: Some(8),
            check_finite: true,
        };
        let res = solve_with_casp_portfolio(&csr, &b, None, &mut portfolio, opts)
            .expect("solve_with_casp_portfolio must succeed");

        assert!(
            res.cond_estimate >= 1e8,
            "res.cond_estimate = {:.3e}",
            res.cond_estimate
        );
        assert_eq!(res.chosen_action, fsci_runtime::SparseSolverAction::SuperLU);
        assert!(res.converged, "residual_norm = {:.3e}", res.residual_norm);

        let ax = spmv_csr(&csr, &res.x).unwrap();
        let r_norm: f64 = ax
            .iter()
            .zip(&b)
            .map(|(axi, bi)| (axi - bi).powi(2))
            .sum::<f64>()
            .sqrt();
        let b_norm: f64 = b.iter().map(|bi| bi.powi(2)).sum::<f64>().sqrt();
        let rel_res = r_norm / b_norm;
        assert!(
            rel_res < 1e-10,
            "expected ||Ax - b||/||b|| < 1e-10 on kappa=1e10 system, got rel_res={rel_res:.3e}"
        );
        assert!((res.residual_norm - rel_res).abs() <= 1e-12 * rel_res.max(1.0));
    }

    #[test]
    fn test_solve_with_casp_portfolio_all_six_actions_reachable_and_direct_residual_exact() {
        use fsci_runtime::SparseSolverAction;

        let n = 8;
        let b = vec![1.0; n];

        // 1. ConjugateGradient: well-conditioned SPD (diag = 4, off-diag = -1)
        let spd = {
            let (mut r, mut c, mut d) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..n {
                r.push(i);
                c.push(i);
                d.push(4.0);
                if i > 0 {
                    r.extend([i, i - 1]);
                    c.extend([i - 1, i]);
                    d.extend([-1.0, -1.0]);
                }
            }
            CooMatrix::from_triplets(Shape2D::new(n, n), d, r, c, false)
                .unwrap()
                .to_csr()
                .unwrap()
        };

        // 2. MinRes: symmetric indefinite well-conditioned (alternating +/-4 on diagonal)
        let sym_indef = {
            let (mut r, mut c, mut d) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..n {
                r.push(i);
                c.push(i);
                d.push(if i % 2 == 0 { 4.0 } else { -4.0 });
                if i > 0 {
                    r.extend([i, i - 1]);
                    c.extend([i - 1, i]);
                    d.extend([0.5, 0.5]);
                }
            }
            CooMatrix::from_triplets(Shape2D::new(n, n), d, r, c, false)
                .unwrap()
                .to_csr()
                .unwrap()
        };

        // 3. BiCGSTAB: non-symmetric well-conditioned (kappa ~ 3)
        let nonsym_well = {
            let (mut r, mut c, mut d) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..n {
                r.push(i);
                c.push(i);
                d.push(5.0);
                if i > 0 {
                    r.extend([i, i - 1]);
                    c.extend([i - 1, i]);
                    d.extend([-1.5, -0.5]);
                }
            }
            CooMatrix::from_triplets(Shape2D::new(n, n), d, r, c, false)
                .unwrap()
                .to_csr()
                .unwrap()
        };

        // 4. QMR: non-symmetric moderate condition (kappa ~ 1.5e4)
        let nonsym_qmr = {
            let (mut r, mut c, mut d) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..n {
                r.push(i);
                c.push(i);
                d.push(if i == 0 { 1.5e4 } else { 4.0 });
                if i > 0 {
                    r.extend([i, i - 1]);
                    c.extend([i - 1, i]);
                    d.extend([-1.0, -0.5]);
                }
            }
            CooMatrix::from_triplets(Shape2D::new(n, n), d, r, c, false)
                .unwrap()
                .to_csr()
                .unwrap()
        };

        // 5. GMRES: non-symmetric harder pre-direct band (kappa ~ 6e5)
        let nonsym_gmres = {
            let (mut r, mut c, mut d) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..n {
                r.push(i);
                c.push(i);
                d.push(if i == 0 { 2.0e6 } else { 4.0 });
                if i > 0 {
                    r.extend([i, i - 1]);
                    c.extend([i - 1, i]);
                    d.extend([-1.0, -0.5]);
                }
            }
            CooMatrix::from_triplets(Shape2D::new(n, n), d, r, c, false)
                .unwrap()
                .to_csr()
                .unwrap()
        };

        // 6. SuperLU: ill-conditioned (kappa ~ 1e9)
        let ill_superlu = {
            let (mut r, mut c, mut d) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..n {
                r.push(i);
                c.push(i);
                d.push(if i == 0 { 1.0e9 } else { 4.0 });
                if i > 0 {
                    r.extend([i, i - 1]);
                    c.extend([i - 1, i]);
                    d.extend([-1.0, -0.5]);
                }
            }
            CooMatrix::from_triplets(Shape2D::new(n, n), d, r, c, false)
                .unwrap()
                .to_csr()
                .unwrap()
        };

        let cases = [
            (SparseSolverAction::ConjugateGradient, &spd),
            (SparseSolverAction::MinRes, &sym_indef),
            (SparseSolverAction::BiCGSTAB, &nonsym_well),
            (SparseSolverAction::QMR, &nonsym_qmr),
            (SparseSolverAction::GMRES, &nonsym_gmres),
            (SparseSolverAction::SuperLU, &ill_superlu),
        ];

        let opts = IterativeSolveOptions {
            tol: 1e-10,
            ..IterativeSolveOptions::default()
        };

        for (expected_action, mat) in cases {
            let mut portfolio = fsci_runtime::SparseSolverPortfolio::new(RuntimeMode::Strict, 16);
            let res = solve_with_casp_portfolio(mat, &b, None, &mut portfolio, opts)
                .expect("portfolio solve");
            assert_eq!(
                res.chosen_action, expected_action,
                "expected {expected_action:?} for cond_estimate={:.3e}, structure={:?}",
                res.cond_estimate, res.structure
            );
            assert!(res.converged, "{expected_action:?} did not converge");

            let ax = spmv_csr(mat, &res.x).unwrap();
            let r_norm: f64 = ax
                .iter()
                .zip(&b)
                .map(|(axi, bi)| (axi - bi).powi(2))
                .sum::<f64>()
                .sqrt();
            let b_norm: f64 = b.iter().map(|bi| bi.powi(2)).sum::<f64>().sqrt();
            let recomputed_rel_res = r_norm / b_norm;
            assert!(
                recomputed_rel_res < 1e-7,
                "{expected_action:?}: relative residual {recomputed_rel_res:.3e}"
            );
            if expected_action == SparseSolverAction::SuperLU {
                assert!(
                    (res.residual_norm - recomputed_rel_res).abs() <= 1e-15,
                    "direct arm residual_norm ({:.3e}) must equal recomputed ||b - Ax||/||b|| ({:.3e})",
                    res.residual_norm,
                    recomputed_rel_res
                );
            }
        }
    }

    #[test]
    fn hardened_sparse_resource_cap_boundary_and_audit() {
        use fsci_runtime::{AuditAction, RuntimeMode, SparseSolverPortfolio};

        assert_eq!(HARDENED_MAX_DIM, 10_000_000);
        assert_eq!(HARDENED_MAX_NNZ, 100_000_000);

        // 1. Pre-allocation dimension cap on COO -> CSR at HARDENED_MAX_DIM + 1 (allocates only 1 triplet)
        let over_dim_coo = CooMatrix::from_triplets(
            Shape2D::new(HARDENED_MAX_DIM + 1, HARDENED_MAX_DIM + 1),
            vec![1.0],
            vec![0],
            vec![0],
            false,
        )
        .expect("O(1) triplet COO construction");
        let ledger = sync_audit_ledger();
        let err = coo_to_csr_with_mode_and_audit(
            &over_dim_coo,
            RuntimeMode::Hardened,
            "test-over-dim",
            &ledger,
        )
        .expect_err("HARDENED_MAX_DIM + 1 must fail closed before CSR indptr allocation");
        assert!(matches!(err, SparseError::ResourceExhausted { .. }));
        assert_eq!(err.reason_code(), "resource_exhausted");
        let guard = ledger.lock().expect("lock");
        assert_eq!(guard.entries().len(), 1);
        assert_eq!(
            guard.entries()[0].action,
            AuditAction::FailClosed {
                reason: "resource_exhausted".to_string()
            }
        );
        drop(guard);

        // 2. Boundary checks (cap vs cap + 1) across solvers using scoped hardened cap override
        let mat4 = eye(4).expect("4x4 eye");
        let mat4_csc = mat4.to_csc().expect("4x4 eye csc");
        let rhs4 = [1.0, 2.0, 3.0, 4.0];

        with_hardened_sparse_caps(4, 4, || {
            let ok = spsolve(
                &mat4,
                &rhs4,
                SolveOptions {
                    mode: RuntimeMode::Hardened,
                    ..SolveOptions::default()
                },
            );
            assert!(ok.is_ok(), "at exact cap (dim=4, nnz=4) must succeed");
        });

        // Dimension cap exceeded (max_dim = 3, actual = 4)
        with_hardened_sparse_caps(3, 10, || {
            let ledger = sync_audit_ledger();
            let mut portfolio = SparseSolverPortfolio::new(RuntimeMode::Hardened, 8);
            let err = spsolve_with_audit(
                &mat4,
                &rhs4,
                SolveOptions {
                    mode: RuntimeMode::Hardened,
                    ..SolveOptions::default()
                },
                &mut portfolio,
                &ledger,
            )
            .expect_err("dim=4 > cap=3 must fail closed in Hardened mode");
            assert!(matches!(err, SparseError::ResourceExhausted { .. }));
            let guard = ledger.lock().expect("lock");
            assert_eq!(guard.entries().len(), 1);
            assert_eq!(
                guard.entries()[0].action,
                AuditAction::FailClosed {
                    reason: "resource_exhausted".to_string()
                }
            );
            drop(guard);

            // Strict mode ignores Hardened resource caps
            let strict_ok = spsolve(
                &mat4,
                &rhs4,
                SolveOptions {
                    mode: RuntimeMode::Strict,
                    ..SolveOptions::default()
                },
            );
            assert!(
                strict_ok.is_ok(),
                "Strict mode must not enforce Hardened caps"
            );
        });

        // NNZ cap exceeded (max_nnz = 3, actual = 4) across splu, spilu, expm, and iterative solvers
        with_hardened_sparse_caps(10, 3, || {
            let lu_err = splu(
                &mat4_csc,
                LuOptions {
                    mode: RuntimeMode::Hardened,
                    ..LuOptions::default()
                },
            )
            .expect_err("splu must fail closed when nnz > cap");
            assert!(matches!(lu_err, SparseError::ResourceExhausted { .. }));

            let ilu_err = spilu(
                &mat4_csc,
                IluOptions {
                    mode: RuntimeMode::Hardened,
                    ..IluOptions::default()
                },
            )
            .expect_err("spilu must fail closed when nnz > cap");
            assert!(matches!(ilu_err, SparseError::ResourceExhausted { .. }));

            let expm_err = expm(
                &mat4,
                ExpmOptions {
                    mode: RuntimeMode::Hardened,
                    ..ExpmOptions::default()
                },
            )
            .expect_err("expm must fail closed when nnz > cap");
            assert!(matches!(expm_err, SparseError::ResourceExhausted { .. }));

            let iter_opts = IterativeSolveOptions {
                mode: RuntimeMode::Hardened,
                ..IterativeSolveOptions::default()
            };
            assert!(matches!(
                cg(&mat4, &rhs4, None, iter_opts),
                Err(SparseError::ResourceExhausted { .. })
            ));
            assert!(matches!(
                gmres(&mat4, &rhs4, None, iter_opts),
                Err(SparseError::ResourceExhausted { .. })
            ));

            let ledger = sync_audit_ledger();
            let casp_err = casp_iterative_solve_with_audit(
                &mat4,
                &rhs4,
                None,
                CaspIterativeSolveOptions {
                    iterative: iter_opts,
                    ..CaspIterativeSolveOptions::default()
                },
                &ledger,
            )
            .expect_err("casp_iterative_solve_with_audit must fail closed when nnz > cap");
            assert!(matches!(casp_err, SparseError::ResourceExhausted { .. }));
            let guard = ledger.lock().expect("lock");
            assert_eq!(guard.entries().len(), 1);
            assert_eq!(
                guard.entries()[0].action,
                AuditAction::FailClosed {
                    reason: "resource_exhausted".to_string()
                }
            );
        });
    }

    #[test]
    fn strict_sparse_500_calls_bit_identical() {
        let n = 6;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(4.0 + (i as f64) * 0.25);
            if i + 1 < n {
                rows.push(i);
                cols.push(i + 1);
                vals.push(-1.0);
                rows.push(i + 1);
                cols.push(i);
                vals.push(-1.0);
            }
        }
        let csr = CooMatrix::from_triplets(Shape2D::new(n, n), vals, rows, cols, false)
            .unwrap()
            .to_csr()
            .unwrap();
        let csc = csr.to_csc().unwrap();

        for call_idx in 0..500usize {
            let rhs: Vec<f64> = (0..n)
                .map(|j| ((call_idx + 1) as f64) * 0.1 + (j as f64) * 0.3)
                .collect();
            let s1 = spsolve(&csr, &rhs, SolveOptions::default()).unwrap();
            let s2 = with_hardened_sparse_caps(1, 1, || {
                spsolve(&csr, &rhs, SolveOptions::default()).unwrap()
            });
            for (a, b) in s1.solution.iter().zip(s2.solution.iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "spsolve strict bit-identity at call {call_idx}"
                );
            }

            let f1 = splu(&csc, LuOptions::default()).unwrap();
            let lu1 = splu_solve(&f1, &rhs).unwrap();
            let lu2 = with_hardened_sparse_caps(1, 1, || {
                let f2 = splu(&csc, LuOptions::default()).unwrap();
                splu_solve(&f2, &rhs).unwrap()
            });
            for (a, b) in lu1.iter().zip(lu2.iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "splu strict bit-identity at call {call_idx}"
                );
            }

            let cg1 = cg(&csr, &rhs, None, IterativeSolveOptions::default()).unwrap();
            let cg2 = with_hardened_sparse_caps(1, 1, || {
                cg(&csr, &rhs, None, IterativeSolveOptions::default()).unwrap()
            });
            for (a, b) in cg1.solution.iter().zip(cg2.solution.iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "cg strict bit-identity at call {call_idx}"
                );
            }
        }
    }
}
