"""
This module contains unit tests for scores.stats.tests.block_bootstrap
"""

try:
    import dask
    import dask.array as da
except:  # noqa: E722 allow bare except here  # pylint: disable=bare-except  # pragma: no cover
    dask = "Unavailable"  # pylint: disable=invalid-name  # pragma: no cover

from collections import OrderedDict
from contextlib import nullcontext

import numpy as np
import pytest
import xarray as xr

import scores.processing.block_bootstrap_impl as block_bootstrap_module
from scores.processing.block_bootstrap_impl import (
    BLOCK_SIZE_ONE_WARNING,
    _block_bootstrap,
    _bootstrap,
    _expand_n_nested_random_indices,
    _get_block_sizes,
    _get_blocked_random_indices,
    _n_nested_blocked_random_indices,
    block_bootstrap,
)


@pytest.mark.parametrize(
    "shape, block_axis, block_size, prev_block_sizes, circular, expected_shape",
    [
        # Test case 1: block_size = 1, no previous block sizes
        ([10, 20, 30], 1, 1, [], True, (10, 20, 30)),
        # Test case 2: block_size > 1, no previous block sizes
        ([10, 20, 30], 0, 3, [], False, (10, 20, 30)),
        # Test case 3: block_size = 1, with previous block sizes
        ([10, 20, 30], 1, 1, [2, 1], True, (10, 20, 30)),
        # Test case 4: block_size > 1, with previous block sizes
        ([10, 20, 30], 0, 3, [2, 1], False, (10, 20, 30)),
        # Test case 5: block_size == length
        ([10, 20, 30], 0, 10, [2, 1], False, (10, 20, 30)),
        # Test case 6: block_size != length and circular
        ([10, 20, 30], 0, 3, [2, 1], True, (10, 20, 30)),
    ],
)
def test__get_blocked_random_indices(shape, block_axis, block_size, prev_block_sizes, circular, expected_shape):
    "Test that _get_blocked_random_indices works as expected"
    indices = _get_blocked_random_indices(shape, block_axis, block_size, prev_block_sizes, circular)
    assert indices.shape == expected_shape


@pytest.mark.parametrize(
    "sizes, n_iteration, circular, expected_shapes",
    [
        (OrderedDict([("dim1", (10, 2)), ("dim2", (5, 2))]), 3, True, [(10, 3), (10, 5, 3)]),
        (OrderedDict([("dim1", (10, 2)), ("dim2", (5, 2))]), 3, False, [(10, 3), (10, 5, 3)]),
    ],
)
def test__n_nested_blocked_random_indices(sizes, n_iteration, circular, expected_shapes):
    """Test that _n_nested_blocked_random_indices returns indices with expected shape"""
    indices = _n_nested_blocked_random_indices(sizes, n_iteration, circular)
    assert len(indices) == len(sizes)
    for (dim, _), expected_shape in zip(sizes.items(), expected_shapes):
        assert indices[dim].shape == expected_shape


@pytest.mark.parametrize(
    "indices, expected_shapes",
    [
        ([np.random.randint(0, 10, (10,)), np.random.randint(0, 5, (10, 3))], [(10,), (10, 3)]),
        (
            [np.random.randint(0, 10, (10,)), np.random.randint(0, 5, (10, 3)), np.random.randint(0, 3, (10, 3, 2))],
            [(10, 1), (10, 3), (10, 3, 2)],
        ),
    ],
)
def test__expand_n_nested_random_indices(indices, expected_shapes):
    """Test _expand_n_nested_random_indices returns indices with expected shape"""
    expanded_indices = _expand_n_nested_random_indices(indices)
    assert len(expanded_indices) == len(indices) + 1
    # Check this function returns `...`
    assert expanded_indices[0] == ...
    # Check dimensions of each array are correctly expanded
    for ind, expected_shape in zip(expanded_indices[1:], expected_shapes):
        assert ind.shape == expected_shape


@pytest.mark.parametrize(
    "objects, blocks, n_iteration, exclude_dims, circular, expected_shape, ignore_warning",
    [
        (
            [xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"])],
            {"dim1": 2, "dim2": 2},
            3,
            None,
            True,
            (10, 5, 3),
            False,
        ),
        (
            [xr.DataArray(np.random.rand(10, 5, 7), dims=["dim1", "dim2", "dim3"])],
            {"dim2": 2, "dim3": 1},
            3,
            [["dim1"]],
            True,
            (10, 5, 7, 3),
            True,
        ),
        # Test excluding 2 dims
        (
            [xr.DataArray(np.random.rand(10, 5, 7, 5), dims=["dim1", "dim2", "dim3", "dim4"])],
            {"dim2": 2, "dim3": 1},
            3,
            [["dim1", "dim4"]],
            True,
            (10, 5, 5, 7, 3),
            True,
        ),
        (
            [
                xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"]),
                xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"]),
            ],
            {"dim1": 2, "dim2": 2},
            3,
            None,
            False,
            (10, 5, 3),
            False,
        ),
        (
            [
                xr.Dataset({"var1": xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"])}),
                xr.Dataset({"var2": xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"])}),
            ],
            {"dim1": 2, "dim2": 2},
            3,
            None,
            True,
            (10, 5, 3),
            False,
        ),
    ],
)
def test__block_bootstrap(objects, blocks, n_iteration, exclude_dims, circular, expected_shape, ignore_warning):
    """Test _block_bootstrap works as expected"""
    with pytest.warns(UserWarning, match="block_size=1") if ignore_warning else nullcontext():
        result = _block_bootstrap(
            objects,
            blocks=blocks,
            n_iteration=n_iteration,
            sizes=_get_block_sizes(objects, blocks),
            exclude_dims=exclude_dims,
            circular=circular,
        )
    for res in result:
        if isinstance(res, xr.Dataset):
            for var in res.data_vars:
                assert res[var].shape == expected_shape
        else:
            assert res.shape == expected_shape


@pytest.mark.parametrize(
    "dims, n_warnings",
    [
        ({"dim1": 2, "dim2": 1}, 1),
        ({"dim1": 1, "dim2": 1}, 2),
    ],
)
def test__block_bootstrap_warns(dims, n_warnings):
    """Warn when block size is 1."""
    with pytest.warns(UserWarning) as warning_msg:
        _ = block_bootstrap(
            [xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"])],
            blocks=dims,
            n_iteration=3,
        )
    assert len(warning_msg) == n_warnings
    assert BLOCK_SIZE_ONE_WARNING in str(warning_msg[0].message)


def test__bootstrap_tuple_return():
    """Test for returning a tuple from _bootstrap"""
    arrays = [np.random.rand(10, 5), np.random.rand(10, 5)]
    indices = [np.random.randint(0, 10, size=10), np.random.randint(0, 10, size=10)]
    result = _bootstrap(*arrays, indices=indices)
    assert isinstance(result, tuple)
    assert result[0].shape == result[1].shape == (10, 5)


@pytest.mark.parametrize(
    "objects, blocks, n_iteration, exclude_dims, circular, expected_exception, match",
    [
        (
            [
                xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"]),
                xr.DataArray(np.random.rand(11, 5), dims=["dim1", "dim2"]),
            ],
            {"dim1": 2, "dim2": 2},
            3,
            None,
            True,
            ValueError,
            "Block dimension dim1 is not the same size on all input arrays",
        ),
        (
            [xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"])],
            {"dim1": 2, "dim2": 2},
            3,
            "invalid",
            True,
            ValueError,
            "exclude_dims should be a list of lists",
        ),
        (
            [xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"])],
            {"dim1": 2, "dim2": 2},
            3,
            [["lead_day"], ["lead_day"], []],
            True,
            ValueError,
            "exclude_dims should be a list of the same length as the number of arrays in array_list",
        ),
        (
            [xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"])],
            {"dim1": 2, "dim3": 2},
            3,
            None,
            True,
            ValueError,
            "At least one input array must contain all dimensions in blocks.keys()",
        ),
        (
            [xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"])],
            {"dim1": 2, "dim2": 50},
            3,
            None,
            True,
            ValueError,
            "`blocks` value for dim2",
        ),
        (
            [xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"])],
            {"dim1": -1, "dim2": 50},
            3,
            None,
            True,
            ValueError,
            "`blocks` value for dim1",
        ),
        (
            [xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"])],
            {"dim1": 2.0, "dim2": 2},
            3,
            None,
            True,
            TypeError,
            "`blocks` must contain integer value for dimension dim1.",
        ),
    ],
)
def test__block_bootstrap_exceptions(objects, blocks, n_iteration, exclude_dims, circular, expected_exception, match):
    """Test _block_bootstrap correctly raises errors"""
    with pytest.raises(expected_exception=expected_exception, match=match):
        block_bootstrap(objects, blocks=blocks, n_iteration=n_iteration, exclude_dims=exclude_dims, circular=circular)


@pytest.mark.parametrize(
    "objects, blocks, n_iteration, exclude_dims, circular, expected_shape, expected_type",
    [
        # Single array bootstrap
        (
            xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"]),
            {"dim1": 2, "dim2": 2},
            3,
            None,
            True,
            (10, 5, 3),
            xr.DataArray,
        ),
        # Multiple arrays bootstrap. Also test it works with NaNs
        (
            [
                xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"]),
                np.nan * xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"]),
            ],
            {"dim1": 2, "dim2": 2},
            3,
            None,
            True,
            (10, 5, 3),
            tuple,
        ),
        # Exclude dimensions
        (
            [xr.DataArray(np.random.rand(10, 5, 7), dims=["dim1", "dim2", "dim3"])],
            {"dim2": 2, "dim3": 2},
            3,
            [["dim1"]],
            True,
            (10, 5, 7, 3),
            xr.DataArray,
        ),
        # Dataset bootstrap. Also test it works with NaNs
        (
            [
                xr.Dataset(
                    {
                        "var1": xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"]),
                        "var2": np.nan * xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"]),
                    }
                )
            ],
            {"dim1": 2, "dim2": 2},
            3,
            None,
            True,
            (10, 5, 3),
            xr.Dataset,
        ),
    ],
)
def test_block_bootstrap(objects, blocks, n_iteration, exclude_dims, circular, expected_shape, expected_type):
    """Test block_bootstrap works as expected"""
    result = block_bootstrap(
        objects, blocks=blocks, n_iteration=n_iteration, exclude_dims=exclude_dims, circular=circular
    )
    if expected_type is tuple:
        assert isinstance(result, tuple)
        assert all(isinstance(res, xr.DataArray) for res in result)
        for res in result:
            assert res.shape == expected_shape
    elif expected_type == xr.Dataset:
        assert isinstance(result, xr.Dataset)
        for var in result.data_vars:
            assert result[var].shape == expected_shape
    else:
        assert isinstance(result, expected_type)
        assert result.shape == expected_shape


def test_block_bootstrap_does_not_modify_input_list():
    """Test that exclude_dims does not change the arrays in the caller's list"""
    obs = xr.DataArray(np.random.rand(10, 5), dims=["time", "station"])
    fcst = xr.DataArray(np.random.rand(10, 5, 3), dims=["time", "station", "member"])
    arrays = [obs, fcst]
    block_bootstrap(arrays, blocks={"time": 2}, n_iteration=3, exclude_dims=[[], ["member"]])
    assert arrays[1].dims == ("time", "station", "member")
    assert arrays[0] is obs
    assert arrays[1] is fcst


def test_block_bootstrap_dask_exclude_dims_multiple_batches(monkeypatch):
    """Test exclude_dims works when dask input is bootstrapped in more than one batch"""
    if dask == "Unavailable":  # pragma: no cover
        pytest.skip("Dask unavailable, could not run test")  # pragma: no cover
    # The array is one 0.76 MB chunk, so a 2 MB limit gives batches of 2 iterations
    # and 3 iterations need 2 calls to _block_bootstrap
    monkeypatch.setattr(block_bootstrap_module, "MAX_BATCH_SIZE_MB", 2)
    fcst = xr.DataArray(np.random.rand(100, 100, 10), dims=["time", "station", "member"]).chunk()
    result = block_bootstrap([fcst], blocks={"time": 2}, n_iteration=3, exclude_dims=[["member"]])
    assert "member" in result.dims
    assert result.sizes["iteration"] == 3


dask_bb_scenarios = [[None, None, None, None, None, None]]
if not dask == "Unavailable":
    dask_bb_scenarios = [
        (
            [xr.DataArray(np.random.rand(10, 5), dims=["dim1", "dim2"]).chunk()],
            {"dim1": 2, "dim2": 2},
            3,
            None,
            True,
            (10, 5, 3),
        ),
        # Dask arrays to meet block_size < 1
        (
            [xr.DataArray(da.random.random((100, 100, 30), chunks=dict(dim1=-1)), dims=["dim1", "dim2", "dim3"])],
            {"dim1": 2, "dim2": 2},
            2,
            None,
            True,
            (30, 100, 100, 2),
        ),
        # Dask arrays for a case with leftover != 0
        (
            [xr.DataArray(da.random.random((100, 100, 10), chunks=dict(dim1=-1)), dims=["dim1", "dim2", "dim3"])],
            {"dim1": 2, "dim2": 2},
            3,
            None,
            True,
            (10, 100, 100, 3),
        ),
        # Dataset with dask arrays
        (
            [
                xr.Dataset(
                    {
                        "var1": xr.DataArray(
                            da.random.random((100, 100, 30), chunks=dict(dim1=-1)), dims=["dim1", "dim2", "dim3"]
                        ),
                        "var2": xr.DataArray(
                            da.random.random((100, 100, 30), chunks=dict(dim1=-1)), dims=["dim1", "dim2", "dim3"]
                        ),
                    }
                )
            ],
            {"dim1": 2, "dim2": 2},
            3,
            None,
            True,
            (30, 100, 100, 3),
        ),
    ]


@pytest.mark.parametrize("objects, blocks, n_iteration, exclude_dims, circular, expected_shape", dask_bb_scenarios)
def test_block_bootstrap_dask(monkeypatch, objects, blocks, n_iteration, exclude_dims, circular, expected_shape):
    """Test block_bootstrap can work with dask arrays"""
    if dask == "Unavailable":  # pragma: no cover
        pytest.skip("Dask unavailable, could not run test")  # pragma: no cover
    # We mock MAX_BATCH_SIZE so that we don't need to pass in large arrays which
    # slow down the tests
    monkeypatch.setattr(block_bootstrap_module, "MAX_BATCH_SIZE_MB", 2)
    result = block_bootstrap(
        objects, blocks=blocks, n_iteration=n_iteration, exclude_dims=exclude_dims, circular=circular
    )
    if isinstance(result, xr.DataArray):
        assert isinstance(result.data, dask.array.Array)
        result = result.compute()
        assert result.shape == expected_shape
        assert isinstance(result.data, np.ndarray)
    else:
        for var in result.data_vars:
            assert isinstance(result[var].data, dask.array.Array)
        result = result.compute()
        for var in result.data_vars:
            assert isinstance(result[var].data, np.ndarray)


@pytest.mark.parametrize("ordering", ["dask-first", "numpy-first", "mixed-dataset", "all-numpy", "all-dask"])
def test_block_bootstrap_mixed_backends(monkeypatch, ordering):
    """Batch by actual Dask chunks, regardless of list or dataset ordering."""
    if dask == "Unavailable":  # pragma: no cover
        pytest.skip("Dask unavailable")
    data = xr.DataArray(
        np.arange(24 * 10, dtype=np.float64).reshape(24, 10),
        dims=["time", "lat"],
        coords={"time": np.arange(24)},
    )
    lazy = data.chunk({"time": -1, "lat": 5})
    eager = data + 1000
    if ordering == "mixed-dataset":
        objects = xr.Dataset({"eager": eager, "lazy": lazy})
    elif ordering == "dask-first":
        objects = [lazy, eager]
    elif ordering == "numpy-first":
        objects = [eager, lazy]
    elif ordering == "all-numpy":
        objects = [data, eager]
    else:
        objects = [lazy, eager.chunk({"time": -1, "lat": 5})]

    # The largest Dask chunk contains 24 * 5 float64 values (960 bytes).
    monkeypatch.setattr(block_bootstrap_module, "MAX_BATCH_SIZE_MB", 1920 / (1024**2))
    real_bootstrap = block_bootstrap_module._block_bootstrap
    batches = []

    def tracked_bootstrap(*args, **kwargs):
        batches.append(kwargs["n_iteration"])
        return real_bootstrap(*args, **kwargs)

    monkeypatch.setattr(block_bootstrap_module, "_block_bootstrap", tracked_bootstrap)
    # Build the eager oracle with identical iteration batching: batching changes
    # random draw shapes, so a single eager call is not an exact seeded oracle.
    expected_batches = [5] if ordering == "all-numpy" else [2, 2, 1]
    random_state = np.random.get_state()
    try:
        np.random.seed(112)
        actual = block_bootstrap(objects, blocks={"time": 3}, n_iteration=5)
        assert batches == expected_batches
        np.random.seed(112)
        reference = []
        for batch in expected_batches:
            reference.append(
                real_bootstrap(
                    [data, eager],
                    blocks={"time": 3},
                    n_iteration=batch,
                    sizes=_get_block_sizes([data, eager], {"time": 3}),
                )
            )
    finally:
        np.random.set_state(random_state)
    first, second = [
        xr.concat(parts, dim="iteration", coords="minimal", compat="override") for parts in zip(*reference)
    ]
    if ordering == "mixed-dataset":
        assert isinstance(actual["lazy"].data, dask.array.Array)
        xr.testing.assert_identical(actual["lazy"].compute(), first.rename("lazy"))
        xr.testing.assert_identical(actual["eager"].compute(), second.rename("eager"))
    else:
        if ordering == "numpy-first":
            actual = actual[::-1]
        if ordering != "all-numpy":
            assert isinstance(actual[0].data, dask.array.Array)
        xr.testing.assert_identical(actual[0].compute(), first)
        xr.testing.assert_identical(actual[1].compute(), second)


def test_block_bootstrap_batches_largest_dask_variable(monkeypatch):
    """The largest Dask variable controls the batch, not larger eager variables."""
    if dask == "Unavailable":  # pragma: no cover
        pytest.skip("Dask unavailable")
    small = xr.DataArray(np.ones((24, 3)), dims=["time", "x"]).chunk({"time": -1})
    large = xr.DataArray(np.ones((24, 5)), dims=["time", "y"]).chunk({"time": -1})
    eager = xr.DataArray(np.ones((24, 100)), dims=["time", "z"])
    dataset = xr.Dataset({"small": small, "eager": eager, "large": large})
    monkeypatch.setattr(block_bootstrap_module, "MAX_BATCH_SIZE_MB", 1920 / (1024**2))
    real_bootstrap = block_bootstrap_module._block_bootstrap
    batches = []

    def tracked_bootstrap(*args, **kwargs):
        batches.append(kwargs["n_iteration"])
        return real_bootstrap(*args, **kwargs)

    monkeypatch.setattr(block_bootstrap_module, "_block_bootstrap", tracked_bootstrap)
    result = block_bootstrap(dataset, blocks={"time": 3}, n_iteration=5)
    assert batches == [2, 2, 1]
    assert result.sizes["iteration"] == 5
    for name in ["small", "large"]:
        assert isinstance(result[name].data, dask.array.Array)
    for name in dataset.data_vars:
        assert (result[name].compute() == 1).all()


@pytest.mark.parametrize("case", ["zero-sized-chunk", "coordinate-named-ds", "inconsistent-variable-chunks"])
def test_block_bootstrap_chunk_size_edge_cases(case):
    """Only chunk metadata is needed, even when Dataset.chunks cannot be read."""
    if dask == "Unavailable":  # pragma: no cover
        pytest.skip("Dask unavailable")
    if case == "zero-sized-chunk":
        obj = xr.DataArray(np.empty((6, 0)), dims=["time", "lat"]).chunk()
    elif case == "coordinate-named-ds":
        obj = xr.DataArray(np.ones((6, 2)), dims=["time", "lat"], coords={"ds": ("time", np.arange(6))}).chunk()
    else:
        data = xr.DataArray(np.ones((6, 2)), dims=["time", "lat"])
        obj = xr.Dataset({"a": data.chunk(), "b": data.chunk({"lat": 1})})
    result = block_bootstrap(obj, blocks={"time": 2}, n_iteration=3)
    result = result.compute()
    assert result.sizes["iteration"] == 3
    if case == "zero-sized-chunk":
        assert result.sizes["lat"] == 0
    elif isinstance(result, xr.DataArray):
        assert (result == 1).all()
    else:
        for name in result.data_vars:
            assert (result[name] == 1).all()


@pytest.mark.parametrize("ordering", ["integer-first", "fraction-first"])
@pytest.mark.parametrize("keep_attrs", [True, False])
@pytest.mark.parametrize("backend", ["mixed", "dask"])
def test_block_bootstrap_dataset_per_variable_dtypes(ordering, keep_attrs, backend):
    """Lazy metadata must match each variable, including in later reductions."""
    if dask == "Unavailable":  # pragma: no cover
        pytest.skip("Dask unavailable")
    integer = xr.DataArray(
        np.arange(24, dtype=np.int8).reshape(6, 4),
        dims=["time", "x"],
        attrs={"units": "count"},
    )
    fraction = (integer.astype(np.float64) + 0.25).assign_attrs(units="fraction")
    variables = {"integer": integer, "fraction": fraction}
    if ordering == "fraction-first":
        variables = dict(reversed(list(variables.items())))
    eager = xr.Dataset(
        variables,
        coords={"time": np.arange(6), "unattached": ("z", ["a", "b"]), "scalar": 3},
        attrs={"description": "dtype regression"},
    )
    mixed = eager.copy()
    mixed["fraction"] = mixed.fraction.chunk({"time": -1, "x": 2})
    if backend == "dask":
        mixed["integer"] = mixed.integer.chunk({"time": -1, "x": 2})
    random_state = np.random.get_state()
    try:
        with xr.set_options(keep_attrs=keep_attrs):
            np.random.seed(52)
            result = block_bootstrap(mixed, blocks={"time": 2}, n_iteration=5)
            np.random.seed(52)
            reference = block_bootstrap(eager, blocks={"time": 2}, n_iteration=5)
            for name in eager.data_vars:
                assert result[name].dtype == reference[name].dtype
                xr.testing.assert_identical(result[name].sum().compute(), reference[name].sum())
            xr.testing.assert_identical(result.compute(), reference)
    finally:
        np.random.set_state(random_state)
