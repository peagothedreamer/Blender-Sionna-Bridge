# SPDX-License-Identifier: GPL-3.0-or-later
"""Opt-in worker-local accelerators for the Sionna RT 2.1.0 PathSolver.

Import only after selecting the Mitsuba backend. No global class, library or
installed package is modified.
"""
import copy

import drjit as dr
import mitsuba as mi
import numpy as np
from sionna.rt.path_solvers import sb_deterministic as sb


class SparseGenerator(sb.SBDeterministicCandidateGenerator):
    """Keep the native hash winners and reuse first-pass ray intersections.

    Each active ray writes at most one hit per bounce. It never reactivates
    after termination. The compact list indexes this history instead of
    constructing a second dense offset buffer and replaying the ray launch.
    """

    _hits = None
    analytic_first = False

    def _sample_radio_material(self, si, *args):
        result = super()._sample_radio_material(si, *args)
        if self._hits is not None:
            active = args[-1]
            index = dr.arange(mi.UInt, self._nrays)
            bounce = dr.scatter_inc(self._cursor, index, active)
            dst = bounce*self._nrays + index
            sample = result[0]
            hit = (dr.reinterpret_array(mi.UInt, si.shape), si.prim_index,
                   si.p.x, si.p.y, si.p.z, sample.sampled_component, sample.pdf)
            for array, value in zip(self._hits, hit, strict=True):
                dr.scatter(array, value, dst, active)
        return result

    def _shoot_and_bounce(self, scene, src, tgt, paths, samples, cap, depth,
                          counters, specular, diffuse, refract, diffract, edge, seed):
        args = (scene, src, tgt, paths, samples, cap, depth, counters,
                specular, diffuse, refract, diffract, edge, seed)
        self.fallback = None
        self.clipped = 0
        nr, nt = dr.width(tgt), dr.width(src)
        rays = nt * samples
        lanes = depth * rays * nr
        if lanes >= 2**32 or nt * cap >= 2**31:
            raise ValueError('Candidate indices exceed the Sionna RT 2.1 limits')
        if diffuse or diffract or edge or cap < nr:
            self.fallback = 'unsupported_options'
        else:
            self._nrays = rays
            self._cursor = dr.zeros(mi.UInt, rays)
            self._hits = [dr.zeros(kind, depth*rays) for kind in
                          (mi.UInt, mi.UInt, mi.Float, mi.Float, mi.Float, mi.UInt, mi.Float)]
            try:
                self._sparse(args, nr, nt, rays, lanes)
            finally:
                self._hits = self._cursor = None
        if self.fallback:
            super()._shoot_and_bounce(*args)
        self.counts, self.total = counters, paths.paths_counter

    @staticmethod
    def _limit(selected, samples, nr, nt, depth, counters, cap):
        # dr.compress preserves order. Within a source the list is already
        # ordered by (depth, ray, target). Compute each winner's local rank
        # from just depth * num_sources run lengths, not the entire lane grid.
        group = selected // (samples * nr)
        sizes = dr.zeros(mi.UInt, depth*nt)
        dr.scatter_add(sizes, mi.UInt(1), group)
        begin = dr.prefix_sum(sizes)
        k = dr.arange(mi.UInt, depth*nt)
        by_tx = dr.gather(mi.UInt, sizes, (k%depth)*nt + k//depth)
        earlier = dr.block_prefix_sum(by_tx, block_size=depth, exclusive=True)
        rank = dr.arange(mi.UInt, dr.width(selected)) - dr.gather(mi.UInt, begin, group)
        rank += dr.gather(mi.UInt, earlier, (group%nt)*depth + group//nt)
        keep = rank + dr.gather(mi.UInt, counters, group%nt) < cap
        return dr.gather(mi.UInt, selected, dr.compress(keep))

    def _sparse(self, args, nr, nt, rays, lanes):
        paths, samples, cap, depth, counters = args[3:8]
        seed = args[-1]
        # Sionna's internal loop takes samples before the output buffer.
        loop = (*args[:3], samples, cap, depth, paths, counters, *args[8:-1],
                self._sampler)
        self._sampler.seed(seed, rays)
        with dr.scoped_set_flag(dr.JitFlag.OptimizeLoops, False):
            packed, minima = self._shoot_and_bounce_loop(*loop, counting_mode=True)
        # The original solver orders lanes by (depth, source, ray, target).
        # SBR with only specular reflection and transmission has no diffuse
        # sentinel. Keep both native minimum-thread hash comparisons.
        expected = (dr.arange(mi.UInt, lanes) // nr) % rays
        win = packed != sb.NO_PATH_RECORDED_MARKER
        if self.analytic_first:
            # Keep the original per-hash minima at every order. Drop only
            # order-one outputs, seeded directly on the terrain below.
            win &= dr.arange(mi.UInt, lanes) >= rays*nr
        for indices, table in zip(sb.extract_hashes_from_u64(packed), minima, strict=True):
            win &= dr.gather(mi.UInt, table, indices, active=win) == expected
        selected = dr.compress(win)
        del packed, minima, indices, table, win, expected
        n = dr.width(selected)
        if not n:
            return
        thread = (selected // nr) % rays
        increment = dr.zeros(mi.UInt, nt)
        dr.scatter_add(increment, mi.UInt(1), thread // samples)
        dr.eval(increment)
        if dr.any(counters + increment > cap):
            selected = self._limit(selected, samples, nr, nt, depth, counters, cap)
            self.clipped = n - dr.width(selected)
            n = dr.width(selected)
            if not n:
                return
            thread = (selected // nr) % rays
            increment = dr.minimum(increment, cap - counters)
        dr.scatter_add(counters, increment, dr.arange(mi.UInt, nt))
        out = dr.arange(mi.UInt,n) + paths.paths_counter
        dr.scatter(paths.source_indices, thread//samples, out)
        dr.scatter(paths.target_indices, selected%nr, out)
        flat = dr.arange(mi.UInt, n*depth)
        lane = dr.gather(mi.UInt, selected, flat//depth)
        level = flat % depth
        valid = level <= lane//(rays*nr)
        pos = level*rays + ((lane//nr)%rays)
        dst = paths.paths_counter*depth + flat
        fields = (paths.shapes, paths.primitives, paths.vertices_x, paths.vertices_y,
                  paths.vertices_z, paths.interaction_types, paths.probs)
        for array, hits in zip(fields, self._hits, strict=True):
            dr.scatter(array.array, dr.gather(type(hits), hits, pos, valid), dst, valid)
        paths.advance_paths_counter(dr.opaque(mi.UInt, n))


class TerrainGenerator(SparseGenerator):
    """Replace order-one SBR candidates by per-link facet images on an XY grid.

    No paths from separate solves are merged. The native image method still
    performs both occlusion tests and identifies the actual reflecting facet.
    """
    analytic_first = True

    def _shoot_and_bounce(self, scene, src, tgt, paths, samples, cap, depth,
                          counters, specular, diffuse, refract, diffract, edge, seed):
        if (len(scene.shapes())!=1 or not specular or diffuse or refract
                or diffract or edge or depth<2):
            raise ValueError('Expected one opaque terrain and at least two bounces')
        mesh = scene.shapes()[0]
        nf,nt,nr = mesh.face_count(),dr.width(src),dr.width(tgt)
        total = nf*nt*nr
        if total >= 2**32:
            raise ValueError('Terrain facet index range exceeded')
        self.first = 0
        # Bound the working set of the double precision geometry filter.
        block = 1 << 20
        for start in range(0,total,block):
            lane = dr.arange(mi.UInt,min(block,total-start)) + start
            tri,link = lane%nf,lane//nf
            a,b,c = [mi.Point3d(mesh.vertex_position(i)) for i in mesh.face_indices(tri)]
            s = mi.Point3d(dr.gather(mi.Point3f,src,link//nr))
            t = mi.Point3d(dr.gather(mi.Point3f,tgt,link%nr))
            normal = dr.normalize(dr.cross(b-a,c-a))
            ds,dt = dr.dot(s-a,normal),dr.dot(t-a,normal)
            ok = (ds>0.) & (dt>0.) & (normal.z>0.)
            mirror = s-2.*ds*normal
            hit = mirror + (ds/dr.select(ok,ds+dt,1.))*(t-mirror)
            for x,y in ((a,b),(b,c),(c,a)):
                ok &= dr.dot(dr.cross(y-x,hit-x),normal) >= -1.e-9
            selected = dr.compress(ok)+start
            count = dr.width(selected)
            self.first += count
            if not count:
                continue
            link,primitive = selected//nf,selected%nf
            incoming = dr.zeros(mi.UInt,nt)
            dr.scatter_add(incoming,mi.UInt(1),link//nr)
            dr.eval(incoming)
            if dr.any(incoming+counters>cap):
                raise ValueError('First-order terrain candidates exceed per-source capacity')
            dr.scatter_add(counters,incoming,dr.arange(mi.UInt,nt))
            out = paths.paths_counter+dr.arange(mi.UInt,count)
            dr.scatter(paths.source_indices,link//nr,out)
            dr.scatter(paths.target_indices,link%nr,out)
            pos = out*depth
            dr.scatter(paths.shapes.array,dr.reinterpret_array(mi.UInt,mi.MeshPtr(mesh)),pos)
            dr.scatter(paths.primitives.array,primitive,pos)
            dr.scatter(paths.interaction_types.array,mi.UInt(sb.InteractionType.SPECULAR),pos)
            dr.scatter(paths.probs.array,mi.Float(1.),pos)
            points = mesh.vertex_position(mesh.face_indices(primitive)[0])
            for field,value in zip((paths.vertices_x,paths.vertices_y,paths.vertices_z),points):
                dr.scatter(field.array,value,pos)
            paths.advance_paths_counter(dr.opaque(mi.UInt,count))
        super()._shoot_and_bounce(scene,src,tgt,paths,samples,cap,depth,counters,
                                  specular,diffuse,refract,diffract,edge,seed)


class PlaneGenerator(sb.SBDeterministicCandidateGenerator):
    """Seed Sionna's image method with all bounded specular plane chains."""
    def __init__(self, scene, support, chains):
        super().__init__()
        self.scene = scene
        self.depth = chains.shape[1]
        self.num_chains = len(chains)
        meshes = scene.shapes()
        # Keep scene alive for the lifetime of the raw Mitsuba shape IDs.
        pointers = [dr.reinterpret_array(mi.UInt, mi.MeshPtr(mesh)) for mesh in meshes]
        self.shapes = dr.concat([mi.UInt(0)] + [pointers[k] for k,_,_ in support])
        self.prims = mi.UInt([0]+[p for _,p,_ in support])
        self.vertices = mi.Point3f(np.asarray([[0.,0.,0.]]+[v for _,_,v in support],
                                              dtype=np.float32).T.copy())
        self.codes = mi.UInt(chains.ravel())
        dr.eval(self.codes, self.shapes, self.prims, self.vertices)

    def __call__(self, *, mi_scene, src_positions, tgt_positions, max_num_paths_per_src,
                 max_depth, los, specular_reflection, diffuse_reflection, refraction,
                 diffraction, edge_diffraction, **unused):
        nt, nr = dr.width(src_positions), dr.width(tgt_positions)
        per_src = nr*(1+self.num_chains)
        if (mi_scene is not self.scene or not specular_reflection or diffuse_reflection
                or refraction or diffraction or edge_diffraction or self.depth != max_depth
                or per_src >= max_num_paths_per_src or per_src*nt > 250000):
            raise ValueError('Unsupported plane search configuration')
        paths = sb.PathsBuffer(nt*per_src, max_depth, False)
        counts = dr.zeros(mi.UInt, nt)
        if los:
            self._los(mi_scene, src_positions, tgt_positions, paths, counts)
        # Fill only the data consumed by the native specular image method.
        # It backtracks through the real mesh, rewriting the vertices, shapes,
        # primitive IDs and propagation directions before EM evaluation.
        n = self.num_chains * nt * nr
        index = dr.arange(mi.UInt, n)
        out = paths.paths_counter + index
        link = index // self.num_chains
        dr.scatter(paths.source_indices, link // nr, out)
        dr.scatter(paths.target_indices, link % nr, out)
        code = dr.tile(self.codes, nt*nr)
        dst = paths.paths_counter*max_depth + dr.arange(mi.UInt, n*max_depth)
        mask = code != 0
        dr.scatter(paths.interaction_types.array, mi.UInt(sb.InteractionType.SPECULAR), dst, mask)
        dr.scatter(paths.probs.array, mi.Float(1.), dst, mask)
        dr.scatter(paths.shapes.array, dr.gather(mi.UInt, self.shapes, code), dst, mask)
        dr.scatter(paths.primitives.array, dr.gather(mi.UInt, self.prims, code), dst, mask)
        v = dr.gather(mi.Point3f, self.vertices, code)
        for axis, values in zip((paths.vertices_x, paths.vertices_y, paths.vertices_z), v):
            dr.scatter(axis.array, values, dst, mask)
        paths.advance_paths_counter(n)
        self.counts, self.total = counts + nr*self.num_chains, paths.paths_counter
        return paths


def prepare_planes(scene, options, panels):
    def mesh_data():
        for mesh in scene.mi_scene.shapes():
            if not isinstance(mesh, mi.Mesh):
                raise panels.Ineligible('non_mesh_shape')
            p = mi.traverse(mesh)
            yield (np.asarray(p['vertex_positions']).reshape(-1, 3),
                   np.asarray(p['faces']).reshape(-1, 3))

    if options.get('refraction', True) or any(options.get(key,False) for key in
            ('diffuse_reflection','diffraction','edge_diffraction')):
        raise panels.Ineligible('unsupported_interactions')
    keys, support = panels.support_planes(mesh_data())
    chains = panels.sequences(len(keys), options['max_depth'], len(scene.transmitters),
                              len(scene.receivers), options['max_num_paths_per_src'])
    return PlaneGenerator(scene.mi_scene, support, chains), keys


class StaticPlanes:
    """Share geometry only inside a single immutable, specular plane sweep.

    Capture the image method's output *before* field evaluation. A path whose
    coefficient vanishes at one carrier can contribute again at the next.
    Cached geometry has no old amplitudes, delays or material coefficients.
    """
    def __init__(self, generator, image):
        self.generator = generator
        self.image = image
        self.geometry = None
        self.reused = False

    def __call__(self, **options):
        if options['mi_scene'] is not self.generator.scene:
            raise ValueError('Static paths belong to a different scene')
        self.reused = self.geometry is not None
        if not self.reused:
            paths = self.generator(**options)
            self.counts, self.total = self.generator.counts, self.generator.total
            return paths
        # PathSolver shrinks the working copy and FieldCalculator can invalidate
        # a path in place. Retain a separate validity array in the snapshot.
        paths = copy.copy(self.geometry)
        paths.valid = dr.copy(self.geometry.valid)
        return paths

    def images(self, **options):
        if self.reused:
            return options['paths']
        paths = self.image(**options)
        paths.discard_invalid()
        # discard_invalid replaces the Dr.Jit counter by a Python int. The
        # next call to PathSolver.shrink expects a device-side counter.
        paths._paths_counter = dr.opaque(mi.UInt, paths.buffer_size)
        self.geometry = copy.copy(paths)
        self.geometry.valid = dr.copy(paths.valid)
        self.geometry.schedule()
        dr.eval()
        return paths


class SweepFields:
    """Replay field kernels with current material, geometry and radio inputs.

    Sionna RT 2.1.0's FieldCalculator writes only valid, a, tau and doppler.
    Pass the buffer as a PyTree to Dr.Jit, explicitly recording those outputs.
    Keep the specialization budget bounded even if SBR path counts vary.
    """
    def __init__(self, scene, calculator):
        self.scene = scene
        self.resident_scenes = ()
        self.calculator = calculator
        self.fallback = None

        @dr.freeze(limit=4)
        def compute(state, options, parameters):
            paths = object.__new__(sb.PathsBuffer)
            vars(paths).update(state)
            result = calculator(paths=paths, **options)
            return result.valid, result.a, result.tau, result.doppler

        self.compute = compute

    def __call__(self, **options):
        paths = options.pop('paths')
        if not paths.buffer_size or self.fallback:
            return self.calculator(paths=paths, **options)
        # The material evaluation is indirect through Mitsuba's BSDF pointers.
        # Make the referenced parameters explicit inputs to the recording.
        # Dr.Jit also traverses indirect calls to shapes in the other live
        # models of the same comparison. They must be in the input tree.
        parameters = [(scene.frequency, scene.mi_scene,
                       [(m.relative_permittivity,m.conductivity,m.thickness)
                        for m in scene.radio_materials.values()])
                      for scene in (self.scene,*self.resident_scenes)]
        try:
            result = self.compute(dict(vars(paths)), options, parameters)
        except RuntimeError as exc:
            if 'record(): validate()' not in str(exc.__cause__):
                raise
            # Another live external material could not be traversed. Never
            # replay an incomplete parameter set or suppress unrelated errors.
            self.fallback = 'untracked_material'
            return self.calculator(paths=paths, **options)
        paths.valid, paths.a, paths.tau, paths.doppler = result
        return paths


def enable_sweep(scene, solver):
    generator = solver._candidate_generator
    if isinstance(generator, PlaneGenerator):
        shared = StaticPlanes(generator, solver._image_method)
        solver._candidate_generator = shared
        solver._image_method = shared.images
    solver._field_calculator = SweepFields(scene, solver._field_calculator)
