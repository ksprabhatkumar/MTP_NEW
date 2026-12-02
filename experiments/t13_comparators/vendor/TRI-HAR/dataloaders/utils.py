import math 
import numpy as np

import scipy as sp
from scipy.fftpack import fft,fftfreq,ifft


class Normalizer(object):
    """
    Normalizes dataframe across ALL contained rows (time steps). Different from per-sample normalization.
    """

    def __init__(self, norm_type, norm_scope="triaxial_scalar"):
        """
        Args:
            norm_type: choose from:
                "standardization", "minmax": normalizes dataframe across ALL contained rows (time steps)
                "per_sample_std", "per_sample_minmax": normalizes each sample separately (i.e. across only its own rows)
            norm_scope: choose from:
                "channel"/"channel_wise": one normalization statistic per dataframe column
                "triaxial_scalar": no offset and one shared scale for each complete xyz stream
                "triaxial_scalar" supports only "standardization" and "per_sample_std".
            mean, std, min_val, max_val: optional (num_feat,) Series of pre-computed values
        """

        self.norm_type = norm_type
        norm_scope = norm_scope or "channel"
        norm_scope_aliases = {
            "channel_wise": "channel",
            "channel-wise": "channel",
        }
        self.norm_scope = norm_scope_aliases.get(norm_scope, norm_scope)
        if self.norm_scope not in ["channel", "triaxial_scalar"]:
            raise ValueError(f'Normalize scope "{self.norm_scope}" not implemented')
        if self.norm_scope == "triaxial_scalar" and self.norm_type in ["minmax", "per_sample_minmax"]:
            raise ValueError(
                "triaxial_scalar is scale-only for vector streams and is only compatible "
                "with standardization or per_sample_std. Use norm_scope='channel' for minmax."
            )

    @staticmethod
    def _parse_triaxial_column(col):
        tokens = str(col).split("_")
        axis_positions = [
            idx for idx, token in enumerate(tokens)
            if token.lower() in ["x", "y", "z"]
        ]
        if len(axis_positions) != 1:
            return None

        axis_idx = axis_positions[0]
        axis = tokens[axis_idx].lower()
        stream_key = (
            axis_idx,
            tuple(token.lower() for idx, token in enumerate(tokens) if idx != axis_idx),
        )
        return stream_key, axis

    def _build_triaxial_groups(self, columns):
        pending_groups = {}
        for col in columns:
            parsed = self._parse_triaxial_column(col)
            if parsed is None:
                continue
            stream_key, axis = parsed
            pending_groups.setdefault(stream_key, {})[axis] = col

        groups = []
        for axis_map in pending_groups.values():
            if all(axis in axis_map for axis in ["x", "y", "z"]):
                groups.append([axis_map[axis] for axis in ["x", "y", "z"]])
        return groups

    @staticmethod
    def _scalar_rms_scale(values):
        values = np.asarray(values, dtype=float).reshape(-1)
        values = values[~np.isnan(values)]
        if values.size == 0:
            return np.nan
        return np.sqrt(np.mean(values ** 2))

    def _fit_triaxial_standardization(self, df):
        self.mean = self.mean.copy()
        self.std = self.std.copy()
        for cols in self.triaxial_groups:
            scale = self._scalar_rms_scale(df.loc[:, cols].to_numpy(copy=False))
            for col in cols:
                self.mean.loc[col] = 0.0
                self.std.loc[col] = scale

    def _normalize_per_sample_triaxial(self, df):
        grouped = df.groupby(by=df.index)
        result = (df - grouped.transform('mean')) / grouped.transform('std')

        if not self.triaxial_groups:
            return result

        row_groups = df.groupby(by=df.index, sort=False).indices
        col_positions = {col: idx for idx, col in enumerate(df.columns)}
        for cols in self.triaxial_groups:
            positions = [col_positions[col] for col in cols]
            for row_positions in row_groups.values():
                values = df.iloc[row_positions, positions].to_numpy(copy=False)
                scale = self._scalar_rms_scale(values)
                result.iloc[row_positions, positions] = values / (scale + np.finfo(float).eps)

        return result

    def fit(self, df):
        self.triaxial_groups = []
        if self.norm_scope == "triaxial_scalar":
            self.triaxial_groups = self._build_triaxial_groups(df.columns)

        if self.norm_type == "standardization":
            self.mean = df.mean(0)
            self.std = df.std(0)
            if self.norm_scope == "triaxial_scalar":
                self._fit_triaxial_standardization(df)
        elif self.norm_type == "minmax":
            self.max_val = df.max()
            self.min_val = df.min()
        elif self.norm_type == "per_sample_std":
            self.max_val = None
            self.min_val = None
        elif self.norm_type == "per_sample_minmax":
            self.max_val = None
            self.min_val = None
        else:
            raise (NameError(f'Normalize method "{self.norm_type}" not implemented'))

    def normalize(self, df):
        """
        Args:
            df: input dataframe
        Returns:
            df: normalized dataframe
        """
        if self.norm_type == "standardization":
            return (df - self.mean) / (self.std + np.finfo(float).eps)

        elif self.norm_type == "minmax":
            return (df - self.min_val) / (self.max_val - self.min_val + np.finfo(float).eps)
        elif self.norm_type == "per_sample_std":
            if self.norm_scope == "triaxial_scalar":
                return self._normalize_per_sample_triaxial(df)
            grouped = df.groupby(by=df.index)
            return (df - grouped.transform('mean')) / grouped.transform('std')
        elif self.norm_type == "per_sample_minmax":
            grouped = df.groupby(by=df.index)
            min_vals = grouped.transform('min')
            return (df - min_vals) / (grouped.transform('max') - min_vals + np.finfo(float).eps)

        else:
            raise (NameError(f'Normalize method "{self.norm_type}" not implemented'))

def components_selection_one_signal(t_signal,freq1,freq2,sampling_freq):
    """
    DC_component: f_signal values having freq between [-0.3 hz to 0 hz] and from [0 hz to 0.3hz] 
                                                                (-0.3 and 0.3 are included)
    
    noise components: f_signal values having freq between [-25 hz to 20 hz[ and from ] 20 hz to 25 hz] 
                                                                  (-25 and 25 hz inculded 20hz and -20hz not included)
    
    selecting body_component: f_signal values having freq between [-20 hz to -0.3 hz] and from [0.3 hz to 20 hz] 
                                                                  (-0.3 and 0.3 not included , -20hz and 20 hz included)
    """

    t_signal=np.array(t_signal)
    t_signal_length=len(t_signal) # number of points in a t_signal
    
    # the t_signal in frequency domain after applying fft
    f_signal=fft(t_signal) # 1D numpy array contains complex values (in C)
    
    # generate frequencies associated to f_signal complex values
    freqs=np.array(sp.fftpack.fftfreq(t_signal_length, d=1/float(sampling_freq))) # frequency values between [-25hz:+25hz]
    
    dc_mask = np.abs(freqs) <= freq1
    body_mask = (np.abs(freqs) > freq1) & (np.abs(freqs) <= freq2)

    f_DC_signal = f_signal * dc_mask
    f_body_signal = f_signal * body_mask

    ################### Inverse the transformation of signals in freq domain ########################
    # applying the inverse fft(ifft) to signals in freq domain and put them in float format
    t_DC_component= ifft(np.array(f_DC_signal)).real
    t_body_component= ifft(np.array(f_body_signal)).real
    #t_noise=ifft(np.array(f_noise_signal)).real
    
    #total_component=t_signal-t_noise # extracting the total component(filtered from noise) 
    #                                 #  by substracting noise from t_signal (the original signal).
    

    #return (total_component,t_DC_component,t_body_component,t_noise) 
    return (t_DC_component,t_body_component) 