# SPDX-License-Identifier: GPL-3.0-or-later
"""PlanarArray settings, local element centres and normalized far-field preview."""
import math
import numpy as np

PATTERNS = ('iso','dipole','hw_dipole','tr38901')
POLARIZATIONS = ('V','H','VH','cross')


def spec(rows,cols,dv=.5,dh=.5,pattern='iso',polarization='V'):
    if pattern not in PATTERNS or polarization not in POLARIZATIONS:
        raise ValueError('未知天线方向图或极化')
    if not all(type(n) is int and n>=1 for n in (rows,cols)):
        raise ValueError('天线行列必须为正整数')
    if not all(math.isfinite(x) and x>0 for x in (dh,dv)):
        raise ValueError('阵元间距必须为正数')
    return dict(num_rows=rows,num_cols=cols,vertical_spacing=float(dv),
                horizontal_spacing=float(dh),pattern=pattern,polarization=polarization)


def ports(config):
    n = config['num_rows']*config['num_cols']
    return n*(2 if config['polarization'] in ('VH','cross') else 1)


def settings(s,lab,side):
    """The original TX/RX count controls remain the column count."""
    cols = getattr(s,side+'_ant')
    if not lab or not lab.arrays:
        return spec(1,cols)
    cfg = spec(getattr(lab,side+'_rows'),cols,getattr(lab,side+'_dv'),
               getattr(lab,side+'_dh'),getattr(lab,side+'_pattern'),getattr(lab,side+'_pol'))
    if ports(cfg)>256:
        raise ValueError('每侧阵列最多 256 个端口，双极化占两个端口')
    return cfg


def positions(cfg):
    """Element centres in wavelength units. Index increases down each column."""
    rows,cols = cfg['num_rows'],cfg['num_cols']
    k = np.arange(rows*cols)
    return np.column_stack((np.zeros(k.size),(k//rows-(cols-1)/2.)*cfg['horizontal_spacing'],
                            ((rows-1)/2.-k%rows)*cfg['vertical_spacing']))


def element_gain(pattern,azimuth,elevation):
    """Single polarization power, linear. Angles in radians, boresight +X."""
    az,el = np.broadcast_arrays(azimuth,elevation)
    if pattern=='iso':
        return np.ones(az.shape)
    if pattern=='dipole':
        return 1.5*np.cos(el)**2
    if pattern=='hw_dipole':
        den = np.cos(el)
        factor = np.divide(np.cos(np.pi*.5*np.sin(el)),den,
                           where=abs(den)>1e-5,out=np.zeros(den.shape))
        return 1.643*factor**2
    if pattern=='tr38901':
        az = (az+np.pi)%(2*np.pi)-np.pi
        loss = np.minimum(30.,12*(az**2+el**2)/np.radians(65.)**2)
        return 10.**((8.-loss)/10.)
    raise ValueError('Unsupported element pattern')


def pattern_grid(config, array=True, az_count=144, el_count=72):
    """Relative power for a uniform in-phase array, not beamformed path gains."""
    az = np.linspace(-np.pi,np.pi,az_count,endpoint=False)
    el = np.linspace(-np.pi/2,np.pi/2,el_count+1)
    a,e = np.meshgrid(az,el)
    unit = np.stack((np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)),axis=-1)
    power = element_gain(config['pattern'],a,e)
    if array:
        for count,spacing,axis in ((config['num_cols'],config['horizontal_spacing'],1),
                                   (config['num_rows'],config['vertical_spacing'],2)):
            # Geometric sum, periodic argument reduction handles grating lobes.
            x = (unit[...,axis]*spacing+.5)%1.-.5
            power *= (np.sinc(count*x)/np.sinc(x))**2
    return unit, power/float(power.max())
