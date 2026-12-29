# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""HDF5 cache handler for ``xarray.DataArray`` outputs (exca has no DataArray handler)."""

import typing as tp

from exca import utils
from exca.cachedict import DumpContext


@DumpContext.register
class Hdf5DataArray:
    """Serialize an ``xarray.DataArray`` to a single ``.h5`` file via h5netcdf."""

    @classmethod
    def __dump_info__(cls, ctx: DumpContext, value: tp.Any) -> dict[str, tp.Any]:
        import xarray as xr

        if not isinstance(value, xr.DataArray):
            raise TypeError(
                f"Hdf5DataArray only supports xr.DataArray, got {type(value)}"
            )
        # to_netcdf needs a named variable; default to "score".
        if value.name is None:
            value = value.rename("score")
        name = ctx.key_path(".h5")
        with utils.temporary_save_path(ctx.folder / name) as tmp:
            value.to_netcdf(tmp, engine="h5netcdf")
        return {"filename": name}

    @classmethod
    def __load_from_info__(cls, ctx: DumpContext, filename: str) -> tp.Any:
        import xarray as xr

        # closed once loaded: xarray >= 2026.12 shares open read handles by path, so a
        # handle left open would keep serving this file after it is rewritten
        with xr.open_dataarray(ctx.folder / filename, engine="h5netcdf") as array:
            return array.load()
