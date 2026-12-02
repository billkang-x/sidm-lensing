"""Central angular kernels for labelled elastic binary-gas collision brackets."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from kinetic_angular_kernel import ElasticGGAngularKernel
from two_state_elastic_transport import CONVENTION


class LabelledElasticAngularKernels:
    def __init__(self,payload):
        if (payload.get('schema')!='labelled_elastic_mixture_amplitudes_v1'
                or not payload.get('complete') or payload['signature'].get('convention')!=CONVENTION):
            raise ValueError('complete supported labelled mixture amplitude reference required')
        self.signature = payload['signature']
        self.sectors = {}
        for sector in ('gg','ee','ge_direct','ge_exchange'):
            rows = []
            for r in payload['rows']:
                a = r['sectors'][sector]
                t = np.asarray(a['t_real'])+1j*np.asarray(a['t_imag'])
                if t.shape!=(self.signature['lmax']+1,) or not np.all(np.isfinite(t)):
                    raise ValueError('invalid retained amplitude vector')
                rows.append(dict(velocity_relative_km_s=r['velocity_relative_km_s'],
                                 t_real=a['t_real'],t_imag=a['t_imag']))
            self.sectors[sector] = ElasticGGAngularKernel(dict(
                schema='elastic_partial_wave_kernel_v1',complete=True,signature=self.signature,rows=rows))

    @classmethod
    def from_file(cls,path: str | Path):
        return cls(json.loads(Path(path).read_text(encoding='utf-8')))

    def pair_kernels(self,s: float,reference_cm2_g: float=1000.,*,follow_species=True):
        if not np.isfinite(s) or s<=0 or not np.isfinite(reference_cm2_g) or reference_cm2_g<=0:
            raise ValueError('finite positive dispersion and reference cross section required')
        gg,ee,direct,exchange = [self.sectors[k] for k in ('gg','ee','ge_direct','ge_exchange')]
        return {
            'gg':lambda g,mu: gg.weight_cm2_g(g*s,mu)/reference_cm2_g,
            'ee':lambda g,mu: ee.weight_cm2_g(g*s,mu)/reference_cm2_g,
            'ge':lambda g,mu: (direct.weight_cm2_g(g*s,mu)
                +exchange.weight_cm2_g(g*s,-mu if follow_species else mu))/reference_cm2_g,
        }

    def relative_speed_rule(self,s: float,order=4):
        return self.sectors['gg'].relative_speed_rule(s,order)
