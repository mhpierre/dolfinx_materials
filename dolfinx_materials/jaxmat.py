#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
Interface to jaxmat behaviors.

@Author  :   Jeremy Bleyer, Ecole Nationale des Ponts et Chaussées, Navier
@Contact :   jeremy.bleyer@enpc.fr
@Time    :   01/11/2025
"""

from dataclasses import fields

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from dolfinx.common import Timer
from jaxmat.materials import MultiphysicsBehavior
from jaxmat.materials.behavior import FiniteStrainBehavior, SmallStrainBehavior
from jaxmat.tensors import Tensor

from dolfinx_materials.generic import Material


def get_shape(val):

    shape = val.shape
    if shape == ():
        return 1
    else:
        return shape[0]


class DataManager:
    def __init__(self, material, ngauss):
        self.ngauss = ngauss
        num_gradients = sum([v for v in material.gradients.values()])
        num_fluxes = sum([v for v in material.fluxes.values()])
        self.K = np.zeros((num_fluxes, num_gradients))
        self.jaxmat_state = material.behavior.init_state(ngauss)
        self.s0 = {}
        self.s1 = {}
        self.external = {}

    def update(self):
        self.s0 = self.s1

    def revert(self):
        self.s1 = self.s0


def _hcat_mixed(arrays):
    """Horizontally concatenate arrays of shape (d,) or (d, n)."""
    prepped = []
    for a in arrays:
        a = np.asarray(a)
        if a.ndim == 1:
            a = a[:, None]  # make it (d, 1)
        elif a.ndim != 2:
            raise ValueError(
                f"Unexpected array shape {a.shape}, expected (d,) or (d,n)."
            )
        prepped.append(a)
    return np.concatenate(prepped, axis=1)


def _merge_special_key(d: dict, special_key: str) -> dict:
    """Flatten the contents of `special_key` into the top-level dict."""
    out = {}
    for k, v in d.items():
        if k == special_key:
            out.update(v.__dict__)  # merge its subkeys
        else:
            out[k] = v  # keep normal keys
    return out


@eqx.filter_jit
def jaxmat_to_dolfinx_state(jaxmat_state):
    def flatten(x):
        if isinstance(x, Tensor):
            return x.array
        else:
            return x

    # flatten Tensor objects into array repr
    dolfinx_state = jax.tree.map(
        flatten, jaxmat_state, is_leaf=lambda x: isinstance(x, Tensor)
    )
    #  merge `internal` sub dict with other entries
    dolfinx_state = _merge_special_key(dolfinx_state.__dict__, "internal")
    return dolfinx_state


#
# def replace_elem(key_type, val):
#     if issubclass(key_type, Tensor):
#         return key_type(array=val)
#     else:
#         return val


def replace_elem(key_type, val):
    if isinstance(key_type, Tensor):
        return type(key_type)(array=jnp.reshape(val, key_type.array.shape))
    return jnp.reshape(val, jnp.shape(key_type))


def _dolfinx_to_jaxmat_state(dolfinx_state, jaxmat_state):
    for key, val in dolfinx_state.items():
        if hasattr(jaxmat_state, key):
            key_type = getattr(jaxmat_state, key)
            jaxmat_state = eqx.tree_at(
                lambda state: getattr(state, key),
                jaxmat_state,
                replace_elem(key_type, val),
            )
        elif hasattr(jaxmat_state.internal, key):
            key_type = getattr(jaxmat_state.internal, key)
            jaxmat_state = eqx.tree_at(
                lambda state: getattr(state.internal, key),
                jaxmat_state,
                replace_elem(key_type, val),
            )
        else:
            raise ValueError(f"Key {key} is missing from material state")
    return jaxmat_state


def as_jaxmat_tensor(tensor_type, array):
    return tensor_type(array=array)


def flatten_material_properties(module):
    out = {}

    def _walk(x, prefix=""):
        if isinstance(x, eqx.Module):
            for field in fields(x):
                # Removes static properties such as solver, adjoint, etc
                if field.metadata.get("static", False):
                    continue

                name = field.name
                val = getattr(x, name)
                _walk(val, f"{prefix}.{name}" if prefix else name)
        else:
            out[prefix] = x

    _walk(module)
    return out


@eqx.filter_jit
def dolfinx_to_jaxmat_state(dx_state, jx_state):
    return eqx.filter_vmap(_dolfinx_to_jaxmat_state, in_axes=0)(
        dx_state, jx_state
    )


class JAXMaterial(Material):
    """Converts a `jaxmat` behavior into a dolfinx-compatible behavior."""

    def __init__(self, behavior, jit=True):
        self.behavior = behavior
        self._state_template = behavior.init_state()
        self.material_properties = flatten_material_properties(self.behavior)
        self.batched_constitutive_update = eqx.filter_vmap(
            jax.jacfwd(self.constitutive_update, argnums=0, has_aux=True),
            in_axes=(0, 0, None),
            out_axes=(0, 0),
        )
        if jit:
            self.batched_constitutive_update = eqx.filter_jit(
                self.batched_constitutive_update
            )
        self._first_pass = True

    def constitutive_update(self, raw_inputs, state, dt):
        # Transform inputs into the right objects for jaxmat
        inputs = {}
        for name, values in raw_inputs.items():
            template = getattr(state, name)
            if isinstance(template, Tensor):
                inputs[name] = type(template)(
                    array=values.reshape(template.array.shape)
                )
            else:
                inputs[name] = values.reshape(template.shape)

        if isinstance(self.behavior, MultiphysicsBehavior):
            fluxes, new_state = self.behavior.constitutive_update(
                inputs, state, dt
            )
            flux_values = [getattr(fluxes, name) for name in self.flux_names]
        else:  # SmallStrain or FiniteStrain
            gradient = inputs[self.gradient_names[0]]
            stress, new_state = self.behavior.constitutive_update(
                gradient, state, dt
            )
            flux_values = [stress]

        internal_dict = (
            {
                name: getattr(new_state.internal, name)
                for name in self.internal_state_variable_names
            }
            if new_state.internal is not None
            else {}
        )

        outputs = dict(zip(self.flux_names, flux_values))
        outputs.update(internal_dict)
        flat_outputs = {
            name: jnp.ravel(value.array if isinstance(value, Tensor) else value)
            for name, value in outputs.items()
        }

        return flat_outputs, new_state

    @property
    def gradient_names(self):
        if isinstance(self.behavior, SmallStrainBehavior):
            return ["strain"]
        elif isinstance(self.behavior, FiniteStrainBehavior):
            return ["F"]
        elif isinstance(self.behavior, MultiphysicsBehavior):
            return list(self.behavior.physics.gradient_names)
        else:
            raise NotImplementedError(
                "Only SmallStrainBehavior, FiniteStrainBehavior and MultiphysicsBeavior jaxmat behaviors are supported."
            )

    @property
    def gradient_sizes(self):
        return [
            get_shape(getattr(self._state_template, name))
            for name in self.gradient_names
        ]

    @property
    def gradients(self):
        return dict(zip(self.gradient_names, self.gradient_sizes, strict=True))

    @property
    def flux_names(self):
        if isinstance(self.behavior, SmallStrainBehavior):
            return ["stress"]
        elif isinstance(self.behavior, FiniteStrainBehavior):
            return ["PK1"]
        elif isinstance(self.behavior, MultiphysicsBehavior):
            return list(self.behavior.physics.flux_names)
        else:
            raise NotImplementedError(
                "Only SmallStrainBehavior, FiniteStrainBehavior and MultiphysicsBeavior jaxmat behaviors are supported."
            )

    @property
    def flux_sizes(self):
        return [
            get_shape(getattr(self._state_template, name))
            for name in self.flux_names
        ]

    @property
    def fluxes(self):
        return dict(zip(self.flux_names, self.flux_sizes, strict=True))

    @property
    def tangent_blocks(self):
        if not isinstance(self.behavior, MultiphysicsBehavior):
            tangent_inputs = self.gradients
            tangent_outputs = self.fluxes

        else:
            external = {
                name: get_shape(getattr(self._state_template, name))
                for name in self.behavior.physics.external_names
            }
            tangent_inputs = {**self.gradients, **external}
            tangent_outputs = {**self.fluxes, **self.internal_state_variables}

        return {
            (output, input_name): (nrows, ncols)
            for output, nrows in tangent_outputs.items()
            for input_name, ncols in tangent_inputs.items()
        }

    @property
    def internal_state_variables(self):
        return {
            key: get_shape(val)
            for key, val in self._state_template.internal.__dict__.items()
        }

    def initialize_external_state_variable(self, name, values):
        self.update_external_state_variable(name, values)
        self.set_initial_state_dict({name: self.data_manager.external[name]})

    def update_external_state_variable(self, name, values):
        physics = getattr(self.behavior, "physics", None)
        if physics is None or name not in physics.external_names:
            raise ValueError(
                f"{name:!r} is not a declared external state variable"
            )

        size = get_shape(getattr(self._state_template, name))
        shape = (self.data_manager.ngauss, size)
        self.data_manager.external[name] = (
            np.asarray(values).reshape(shape).copy()
        )

    def get_default_internal_state(self):
        internal = self._state_template.internal
        if internal is None:
            return {}
        return {
            name: np.asarray(
                value.array if isinstance(value, Tensor) else value
            )
            for name, value in vars(internal).items()
        }

    def set_data_manager(self, ngauss):
        # Setting the material data manager
        self.data_manager = DataManager(self, ngauss)

    def get_initial_state_dict(self):
        return self.data_manager.s0

    def get_final_state_dict(self):
        return self.data_manager.s1

    def set_initial_state_dict(self, state):
        self.data_manager.s0 = state

    def integrate(self, gradients, dt=0):
        with Timer("jaxmat: dolfinx to jaxmat conversion"):
            state = self.get_initial_state_dict()
            jx_state = self.data_manager.jaxmat_state
            jx_state = dolfinx_to_jaxmat_state(state, jx_state)

        if self._first_pass:
            timer_name = "jaxmat: First pass (includes jit compilation)"
            self._first_pass = False
        else:
            timer_name = "jaxmat: Constitutive update"

        # Make gradients and external state variables dict
        cuts = np.cumsum(self.gradient_sizes)[:-1]
        inputs = dict(
            zip(self.gradient_names, np.split(gradients, cuts, axis=1))
        )
        inputs.update(self.data_manager.external)

        with Timer(timer_name):
            tg_blocks, new_jx_state = self.batched_constitutive_update(
                inputs, jx_state, dt
            )
            # Recover tangent operator from blocks
            Ct_array = np.concatenate(
                [
                    np.asarray(tg_blocks[y][x]).reshape(len(gradients), ny * nx)
                    for (y, x), (ny, nx) in self.tangent_blocks.items()
                ],
                axis=1,
            )

        with Timer("jaxmat: jaxmat to dolfinx conversion"):
            new_dx_state = jaxmat_to_dolfinx_state(new_jx_state)
            self.data_manager.s1 = new_dx_state
            # stress = new_dx_state.get(self.flux_names[0])
            fluxes = _hcat_mixed(
                [new_dx_state[name] for name in self.flux_names]
            )
            isv = _hcat_mixed(
                [
                    new_dx_state[key]
                    for key in self.internal_state_variable_names
                ]
            )
        return (
            fluxes,
            isv,
            Ct_array,
        )
