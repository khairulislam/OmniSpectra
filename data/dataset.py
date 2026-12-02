from torch.utils.data import Dataset
from datasets import load_dataset
import h5py, torch, numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder

class MixedSpectra(Dataset):
    def __init__(self, names:list[str]):
        """
        Args:
            datasets: list of Dataset objects (e.g., SDSS, DESI, APOGEE)
            max_length: how many samples to expose via len()
        """
        
        self.datasets = []
        for name in names:
            ds = load_dataset(name, split="train", cache_dir='./datasets')
            ds.add_column("source", [name] * len(ds))
            self.datasets.append(ds)
        self.names = names

        self.lengths = [len(ds) for ds in self.datasets]
        self.total_length = sum(self.lengths)

    def __len__(self):
        return self.total_length

    def __getitem__(self, idx):
        dataset_index = 0
        while (idx>=self.lengths[dataset_index]):
            idx -= self.lengths[dataset_index]
            dataset_index += 1
        dataset_index = dataset_index % len(self.names)

        item = self.datasets[dataset_index][idx]['spectrum']
        return {
            # .unsqueeze(1) to make it (L, 1)
            "spectrum_flux": torch.tensor(item["flux"], dtype=torch.float32).unsqueeze(1),
            "spectrum_lambda": torch.tensor(item["lambda"], dtype=torch.float32).unsqueeze(1),
            "source": self.names[dataset_index],
            "id": idx
        }

class MixedHDF5Spectra(Dataset):
    def __init__(self, datasets:list[Dataset], lsf_scale_range: float = None):
        """
        Args:
            datasets: list of Dataset objects (e.g., SDSS, DESI, APOGEE)
            max_length: how many samples to expose via len()
            lsf_scale_range: if set (e.g. 2.0), multiply each spectrum's LSF sigma by a
                fixed factor log-uniform in [1/r, r], keyed on the global index so the
                same spectrum always gets the same miscalibration (LSF robustness test).
        """

        self.datasets = datasets
        self.lsf_scale_range = lsf_scale_range

        self.lengths = [len(ds) for ds in self.datasets]
        self.total_length = sum(self.lengths)

    def __len__(self):
        return self.total_length

    def __getitem__(self, idx):
        global_idx = idx
        dataset_index = 0
        while (idx>=self.lengths[dataset_index]):
            idx -= self.lengths[dataset_index]
            dataset_index += 1

        item = self.datasets[dataset_index][idx]
        if self.lsf_scale_range and 'spectrum_lsf_sigma' in item:
            u = ((global_idx * 2654435761) % 2**32) / 2**32      # Knuth hash -> [0, 1)
            item['spectrum_lsf_sigma'] = item['spectrum_lsf_sigma'] * self.lsf_scale_range ** (2 * u - 1)
        return item

    def make_groups(self, global_indices) -> list:
        """Bucket global_indices by sub-dataset. Returns one list of global indices
        (indices into this MixedHDF5Spectra) per sub-dataset."""
        offsets = [0]
        for l in self.lengths:
            offsets.append(offsets[-1] + l)
        groups = [[] for _ in self.datasets]
        for gidx in global_indices:
            for ds_i in range(len(self.datasets)):
                if offsets[ds_i] <= gidx < offsets[ds_i + 1]:
                    groups[ds_i].append(gidx)
                    break
        return groups

class DatasetGroupedBatchSampler(torch.utils.data.Sampler):
    """Each batch draws all samples from one sub-dataset, chosen per batch with
    probability proportional to len(group) ** alpha.

    This eliminates cross-survey padding waste: a batch of SDSS spectra (~389
    patches) is never padded to DESI length (~769 patches). alpha=1 samples
    surveys in proportion to their size; alpha<1 (temperature sampling, as in
    multilingual LM pretraining) up-weights the small surveys. Each group cycles
    through its own reshuffled batches, so a small group repeats rather than
    running out.

    Args:
        groups: one list of global MixedHDF5Spectra indices per sub-dataset.
                Call `MixedHDF5Spectra.make_groups(split_indices)` to build these.
        batch_size: samples per batch.
        drop_last: drop the tail of each group that doesn't fill a full batch.
        alpha: sampling temperature exponent.
    """

    def __init__(self, groups: list, batch_size: int, drop_last: bool = True, alpha: float = 1.0):
        self.groups = groups
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.n_batches = [len(g) // batch_size if drop_last else -(-len(g) // batch_size) for g in groups]
        self.probs = torch.tensor([len(g) for g in groups], dtype=torch.float) ** alpha
        self.probs[torch.tensor(self.n_batches) == 0] = 0.0

    def _group_batches(self, i: int) -> list:
        g = torch.tensor(self.groups[i], dtype=torch.long)[torch.randperm(len(self.groups[i]))].tolist()
        return [g[k * self.batch_size:(k + 1) * self.batch_size] for k in range(self.n_batches[i])]

    def __iter__(self):
        queues = [[] for _ in self.groups]
        for _ in range(len(self)):
            ds = torch.multinomial(self.probs, 1).item()
            if not queues[ds]:
                queues[ds] = self._group_batches(ds)
            yield queues[ds].pop()

    def __len__(self):
        return sum(self.n_batches)


def list_h5_files(directory):
    return [str(file) for file in Path(directory).rglob("*.h5")]

def list_hdf5_files(directory):
    return [str(file) for file in Path(directory).rglob("*.hdf5")]

class DESI(Dataset):
    # DESI EDR — 7,781 pixels/spectrum, 3,600–9,824 Å, 0.80 Å/pix (uniform log-λ grid).
    # Targets: BGS, LRG, ELG, QSO. No chip gaps; ivar=0 only at sky-subtraction failures.
    #
    # 'BGS_TARGET', 'BRICKID', 'BRICKNAME', 'BRICK_OBJID', 'CHI2', 'CMX_TARGET', 
    # 'COADD_EXPTIME', 'COADD_FIBERSTATUS', 'COADD_NUMEXP', 'COADD_NUMNIGHT', 
    # 'COADD_NUMTILE', 'COEFF', 'DELTACHI2', 'DESI_TARGET', 'EBV', 'FA_TARGET', 'FA_TYPE', 
    # 'FIBERFLUX_G', 'FIBERFLUX_R', 'FIBERFLUX_Z', 'FIBERTOTFLUX_G', 'FIBERTOTFLUX_R', 
    # 'FIBERTOTFLUX_Z', 'FLUX_G', 'FLUX_IVAR_G', 'FLUX_IVAR_R', 'FLUX_IVAR_W1', 'FLUX_IVAR_W2', 
    # 'FLUX_IVAR_Z', 'FLUX_R', 'FLUX_W1', 'FLUX_W2', 'FLUX_Z', 'GAIA_PHOT_BP_MEAN_MAG', 
    # 'GAIA_PHOT_G_MEAN_MAG', 'GAIA_PHOT_RP_MEAN_MAG', 'HEALPIX', 'MASKBITS', 'MEAN_DELTA_X', 
    # 'MEAN_DELTA_Y', 'MEAN_FIBER_DEC', 'MEAN_FIBER_RA', 'MEAN_PSF_TO_FIBER_SPECFLUX', 'MORPHTYPE', 
    # 'MWS_TARGET', 'NCOEFF', 'NPIXELS', 'NUMOBS_INIT', 'OBJTYPE', 'OBSCONDITIONS', 'PARALLAX', 'PHOTSYS', 
    # 'PLATE_DEC', 'PLATE_RA', 'PMDEC', 'PMRA', 'PRIORITY_INIT', 'PROGRAM', 'REF_CAT', 'REF_EPOCH', 
    # 'REF_ID', 'RELEASE', 'RMS_DELTA_X', 'RMS_DELTA_Y', 'SCND_TARGET', 'SERSIC', 'SHAPE_E1', 'SHAPE_E2', 
    # 'SHAPE_R', 'SPECTYPE', 'SPGRPVAL', 'STD_FIBER_DEC', 'STD_FIBER_RA', 'SUBPRIORITY', 'SUBTYPE', 
    # 'SURVEY', 'SV1_BGS_TARGET', 'SV1_DESI_TARGET', 'SV1_MWS_TARGET', 'SV1_SCND_TARGET', 'SV2_BGS_TARGET', 
    # 'SV2_DESI_TARGET', 'SV2_MWS_TARGET', 'SV2_SCND_TARGET', 'SV3_BGS_TARGET', 'SV3_DESI_TARGET', 
    # 'SV3_MWS_TARGET', 'SV3_SCND_TARGET', 'SV_NSPEC', 'SV_PRIMARY', 'TARGETID', 'TARGET_DEC', 'TARGET_RA', 
    # 'TSNR2_BGS', 'TSNR2_BGS_B', 'TSNR2_BGS_R', 'TSNR2_BGS_Z', 'TSNR2_ELG', 'TSNR2_ELG_B', 'TSNR2_ELG_R', 
    # 'TSNR2_ELG_Z', 'TSNR2_GPBBACKUP', 'TSNR2_GPBBACKUP_B', 'TSNR2_GPBBACKUP_R', 'TSNR2_GPBBACKUP_Z', 
    # 'TSNR2_GPBBRIGHT', 'TSNR2_GPBBRIGHT_B', 'TSNR2_GPBBRIGHT_R', 'TSNR2_GPBBRIGHT_Z', 'TSNR2_GPBDARK', 
    # 'TSNR2_GPBDARK_B', 'TSNR2_GPBDARK_R', 'TSNR2_GPBDARK_Z', 'TSNR2_LRG', 'TSNR2_LRG_B', 'TSNR2_LRG_R', 
    # 'TSNR2_LRG_Z', 'TSNR2_LYA', 'TSNR2_LYA_B', 'TSNR2_LYA_R', 'TSNR2_LYA_Z', 'TSNR2_QSO', 'TSNR2_QSO_B', 
    # 'TSNR2_QSO_R', 'TSNR2_QSO_Z', 'Z', 'ZCAT_NSPEC', 'ZCAT_PRIMARY', 'ZERR', 'ZWARN', 'dec', 'healpix', 
    # 'object_id', 'ra', 'spectrum_flux', 'spectrum_ivar', 'spectrum_lambda', 
    # 'spectrum_lsf', 'spectrum_lsf_sigma', 'spectrum_mask'

    def __init__(
        self, root,
        additional_keys = [
            "spectrum_lambda", "spectrum_ivar", 
            "spectrum_mask", "spectrum_lsf_sigma"
        ],
        add_dim = True
    ):
        self._files = [
            h5py.File(path) for path in list_hdf5_files(root)
        ]
        self.keys = ["spectrum_flux"] + additional_keys
        self.add_dim = add_dim

        # print(self._files)
        self._lengths = [len(file["object_id"]) for file in self._files]
        self.total_length = sum(self._lengths)

    def __len__(self):
        return self.total_length

    def __getitem__(self, index: int):
        file_index = 0
        for i in range(len(self._lengths)):
            if index >= self._lengths[i]:
                index -= self._lengths[i]
            else:
                file_index = i
                break
        
        file = self._files[file_index]

        results = {}
        for key in self.keys:
            value = file[key][index]
            dtype = torch.float32 if key != "spectrum_mask" else torch.bool 
            value = torch.tensor(value, dtype=dtype)
            if self.add_dim:
                value = value.unsqueeze(1)
            results[key] = value 

        results['source'] = 'desi'

        return results

class DESIClassification(Dataset):
    def __init__(
        self, root, target='OBJTYPE',
        additional_keys = [
            "spectrum_lambda", "spectrum_ivar",
            "spectrum_mask", "spectrum_lsf_sigma"
        ],
        add_dim = True
    ):
        self.file_paths = list_hdf5_files(root)
        self._files = [
            h5py.File(path, 'r') for path in self.file_paths
        ]
        self._lengths = [len(file["object_id"]) for file in self._files]
        self.total_length = sum(self._lengths)
        self.target = target

        self.keys = ["spectrum_flux"] + additional_keys
        self.add_dim = add_dim

        source_types = set()
        ## shorter hack, use more if first two don't have all targets
        for file in self._files[:min(2, len(self._files))]:
            source_types.update(file[target])

        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(list(source_types))

    def __len__(self):
        return self.total_length

    def __getitem__(self, index: int):
        file_index = 0
        for i in range(len(self._lengths)):
            if index >= self._lengths[i]:
                index -= self._lengths[i]
            else:
                file_index = i
                break

        file = self._files[file_index]

        results = {}
        for key in self.keys:
            value = file[key][index]
            dtype = torch.float32 if key != "spectrum_mask" else torch.bool
            value = torch.tensor(value, dtype=dtype)
            if self.add_dim:
                value = value.unsqueeze(1)
            results[key] = value

        results['target'] = self.label_encoder.transform([file[self.target][index]])[0]

        return results

class SDSS(Dataset):
    # Pixel count and wavelength range differ by sub-survey (all log-λ grids):
    #   sdss / segue1 / segue2 : 3,865 pix, 3,788–9,222 Å, ~1.36 Å/pix
    #   boss / eboss           : 4,651 pix, ~3,600–10,394 Å, ~1.40 Å/pix
    #                            (first few pixels may be -1 sentinels; valid data starts ~3,600 Å)
    # Do not mix sub-surveys in the same DataLoader — pixel counts differ and collation will fail.
    #
    ## Available
    # 'ANCILLARY_TARGET1', 'ANCILLARY_TARGET2', 'ANYANDMASK', 'ANYORMASK', 
    # 'BESTOBJID', 'BLUEFIBER', 'BOSS_SPECOBJ_ID', 'BOSS_TARGET1', 'BOSS_TARGET2', 
    # 'CALIBFLUX', 'CALIBFLUX_IVAR', 'CHI68P', 'CHUNK', 'CLASS', 'CLASS_NOQSO', 
    # 'CLASS_PERSON', 'COMMENTS_PERSON', 'CX', 'CY', 'CZ', 'DEREDSN2', 'DESIGNID', 
    # 'DOF', 'EBOSS_TARGET0', 'EBOSS_TARGET1', 'EBOSS_TARGET2', 'EBOSS_TARGET_ID', 
    # 'ELODIE_BV', 'ELODIE_DOF', 'ELODIE_FEH', 'ELODIE_FILENAME', 'ELODIE_LOGG', 
    # 'ELODIE_OBJECT', 'ELODIE_RCHI2', 'ELODIE_SPTYPE', 'ELODIE_TEFF', 'ELODIE_Z', 
    # 'ELODIE_Z_ERR', 'ELODIE_Z_MODELERR', 'FIBERID', 'FIRSTRELEASE', 'FLUXOBJID', 
    # 'FRACNSIGHI', 'FRACNSIGLO', 'FRACNSIGMA', 'INSTRUMENT', 'LAMBDA_EFF', 'LEGACY_TARGET1', 
    # 'LEGACY_TARGET2', 'MARVELS_TARGET1', 'MARVELS_TARGET2', 'MJD', 'NPOLY', 'NSPECOBS', 
    # 'NTURNOFF', 'OBJID', 'PLATE', 'PLATEID', 'PLATEQUALITY', 'PLATERUN', 'PLATESN2', 
    # 'PLUG_DEC', 'PLUG_RA', 'PRIMTARGET', 'PROGRAMNAME', 'RCHI2', 'RCHI2DIFF', 'RCHI2DIFF_NOQSO', 
    # 'RUN1D', 'RUN2D', 'SECTARGET', 'SEGUE1_TARGET1', 'SEGUE1_TARGET2', 'SEGUE2_TARGET1', 
    # 'SEGUE2_TARGET2', 'SNTURNOFF', 'SN_MEDIAN', 'SN_MEDIAN_ALL', 'SOURCETYPE', 'SPEC1_G', 
    # 'SPEC1_I', 'SPEC1_R', 'SPEC2_G', 'SPEC2_I', 'SPEC2_R', 'SPECBOSS', 'SPECIAL_TARGET1', 
    # 'SPECIAL_TARGET2', 'SPECLEGACY', 'SPECOBJID', 'SPECPRIMARY', 'SPECSDSS', 'SPECSEGUE', 
    # 'SPECSEGUE1', 'SPECSEGUE2', 'SPECTROFLUX', 'SPECTROFLUX_IVAR', 'SPECTROGRAPHID', 
    # 'SPECTROSKYFLUX', 'SPECTROSYNFLUX', 'SPECTROSYNFLUX_IVAR', 'SUBCLASS', 'SUBCLASS_NOQSO', 
    # 'SURVEY', 'TARGETOBJID', 'TARGETTYPE', 'TCOLUMN', 'TFILE', 'THETA', 'THING_ID', 
    # 'THING_ID_TARGETING', 'TILE', 'VDISP', 'VDISPCHI2', 'VDISPDOF', 'VDISPNPIX', 'VDISPZ', 
    # 'VDISPZ_ERR', 'VDISP_ERR', 'WAVEMAX', 'WAVEMIN', 'WCOVERAGE', 'XFOCAL', 'YFOCAL', 'Z', 
    # 'ZOFFSET', 'ZWARNING', 'ZWARNING_NOQSO', 'Z_CONF_PERSON', 'Z_ERR', 'Z_ERR_NOQSO', 'Z_NOQSO', 
    # 'Z_PERSON', 'dec', 'healpix', 'object_id', 'ra', 'spectrum_flux', 'spectrum_ivar', 
    # 'spectrum_lambda', 'spectrum_lsf_sigma', 'spectrum_mask'
    
    def __init__(
        self, root,
        additional_keys = [
            "spectrum_lambda", "spectrum_ivar", 
            "spectrum_mask", "spectrum_lsf_sigma"
        ],
        add_dim = True
    ):
        self.keys = ["spectrum_flux"] + additional_keys
        self.file_paths = list_hdf5_files(root)
        self._files = [
            h5py.File(path) for path in self.file_paths
        ]

        self.add_dim = add_dim
        # print(self._files)
        self._lengths = [len(file["object_id"]) for file in self._files]
        self.total_length = sum(self._lengths)

    def __len__(self):
        return self.total_length

    def __getitem__(self, index: int):
        file_index = 0
        for i in range(len(self._lengths)):
            if index >= self._lengths[i]:
                index -= self._lengths[i]
            else:
                file_index = i
                break

        sources = ['boss', 'eboss', 'segue1', 'segue2', 'sdss']
        source = 'sdss'
        for item in sources:
            if f'/{item}/' in self.file_paths[file_index]:
                source = item
                break
        
        file = self._files[file_index]
        results = {}
        for key in self.keys:
            value = file[key][index]
            dtype = torch.float32 if key != "spectrum_mask" else torch.bool 
            value = torch.tensor(value, dtype=dtype)
            if self.add_dim:
                value = value.unsqueeze(1)
            results[key] = value 

        results['source'] = source 
        return results
        
class SDSSRegression(Dataset):
    def __init__(
        self, root, class_type=b'STAR  ',
        targets=['ELODIE_LOGG', 'ELODIE_TEFF', 'ELODIE_FEH'],
        additional_keys = [
            "spectrum_lambda", "spectrum_ivar", 
            "spectrum_mask", "spectrum_lsf_sigma"
        ],
        add_dim = True
    ):
        self.keys = ["spectrum_flux"] + additional_keys
        self.add_dim = add_dim

        self.file_paths = list_hdf5_files(root)
        self._files = [
            h5py.File(path, 'r') for path in self.file_paths
        ]
        # print(self._files)
        self._lengths = [] 
        true_indices = []
        for file_index, file in tqdm(enumerate(self._files), total=len(self._files)):
            last_length = len(true_indices)
            for index, class_ in enumerate(file['CLASS']):
                if class_ == class_type:
                    true_indices.append((file_index, index))
            
            self._lengths.append(len(true_indices) - last_length)
        self.true_indices = true_indices

        self.total_length = len(true_indices)
        
        assert type(targets) == list and len(targets) > 0, "targets must be a non-empty list of strings"
        self.targets = targets

    def __len__(self):
        return self.total_length

    def __getitem__(self, index: int):
        file_index, index = self.true_indices[index]
            
        file = self._files[file_index]
        results = {}

        for key in self.keys:
            value = file[key][index]
            dtype = torch.float32 if key != "spectrum_mask" else torch.bool 
            value = torch.tensor(value, dtype=dtype)
            if self.add_dim:
                value = value.unsqueeze(1)
            results[key] = value 

        results['target'] = [file[target][index] for target in self.targets]
        for target in self.targets:
            results[target] = float(file[target][index])

        return results
    
class SDSSClassification(Dataset):
    def __init__(
        self, root, target='CLASS',
        additional_keys = [
            "spectrum_lambda", "spectrum_ivar", 
            "spectrum_mask", "spectrum_lsf_sigma"
        ],
        add_dim = True # one extra dimension needed for OmniSpectrum to patchify
    ):
        self.file_paths = list_hdf5_files(root)
        self._files = [
            h5py.File(path, 'r') for path in self.file_paths
        ]
        # print(self._files)
        self._lengths = [len(file["object_id"]) for file in self._files]
        self.total_length = sum(self._lengths)
        self.target = target

        self.keys = ["spectrum_flux"] + additional_keys 
        self.add_dim = add_dim
        
        source_types = set()
        ## shorter hack, use more if first two don't have all targets
        for file in self._files[:min(2, len(self._files))]:
            source_types.update(file[target])
        
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(list(source_types))

    def __len__(self):
        return self.total_length

    def __getitem__(self, index: int):
        file_index = 0
        for i in range(len(self._lengths)):
            if index >= self._lengths[i]:
                index -= self._lengths[i]
            else:
                file_index = i
                break
            
        file = self._files[file_index]

        results = {}
        for key in self.keys:
            value = file[key][index]
            dtype = torch.float32 if key != "spectrum_mask" else torch.bool 
            value = torch.tensor(value, dtype=dtype)
            if self.add_dim:
                value = value.unsqueeze(1)
            results[key] = value 

        results['target'] = self.label_encoder.transform([file[self.target][index]])[0]

        return results


class Gaia(Dataset):
    # Approx 122M samples 
    # Source: https://users.flatironinstitute.org/~polymathic/data/MultimodalUniverse/v1/gaia/gaia/
    
    # Available keys

    # 'ag_gspphot', 'ag_gspphot_lower', 'ag_gspphot_upper', 'astrometric_chi2_al', 'astrometric_excess_noise', 
    # 'astrometric_excess_noise_sig', 'astrometric_gof_al', 'astrometric_matched_transits', 'astrometric_n_bad_obs_al', 
    # 'astrometric_n_good_obs_al', 'astrometric_n_obs_ac', 'astrometric_n_obs_al', 'astrometric_params_solved', 
    # 'astrometric_primary_flag', 'astrometric_sigma5d_max', 'azero_gspphot', 'azero_gspphot_lower', 'azero_gspphot_upper',
    # 'b', 'bp_g', 'bp_rp', 'classprob_dsc_combmod_galaxy', 'classprob_dsc_combmod_quasar', 'classprob_dsc_combmod_star', 
    # 'coeff', 'coeff_error', 'dec', 'dec_error', 'dec_parallax_corr', 'dec_pmdec_corr', 'dec_pmra_corr', 
    # 'dec_pseudocolour_corr', 'distance_gspphot', 'distance_gspphot_lower', 'distance_gspphot_upper', 
    # 'duplicated_source', 'ebpminrp_gspphot', 'ebpminrp_gspphot_lower', 'ebpminrp_gspphot_upper', 'ecl_lat',
    # 'ecl_lon', 'g_rp', 'grvs_mag', 'grvs_mag_error', 'grvs_mag_nb_transits', 'has_epoch_photometry', 'has_epoch_rv',
    # 'has_mcmc_gspphot', 'has_mcmc_msc', 'has_rvs', 'has_xp_continuous', 'has_xp_sampled', 'healpix', 
    # 'in_andromeda_survey', 'in_galaxy_candidates', 'in_qso_candidates', 'ipd_frac_multi_peak', 'ipd_frac_odd_win', 
    # 'ipd_gof_harmonic_amplitude', 'ipd_gof_harmonic_phase', 'l', 'libname_gspphot', 'logg_gspphot', 
    # 'logg_gspphot_lower', 'logg_gspphot_upper', 'matched_transits', 'matched_transits_removed', 'mh_gspphot',
    # 'mh_gspphot_lower', 'mh_gspphot_upper', 'new_matched_transits', 'non_single_star', 'nu_eff_used_in_astrometry', 
    # 'parallax', 'parallax_error', 'parallax_over_error', 'parallax_pmdec_corr', 'parallax_pmra_corr', 
    # 'parallax_pseudocolour_corr', 'phot_bp_mean_flux', 'phot_bp_mean_flux_error', 'phot_bp_mean_flux_over_error', 
    # 'phot_bp_mean_mag', 'phot_bp_n_blended_transits', 'phot_bp_n_contaminated_transits', 'phot_bp_n_obs', 
    # 'phot_bp_rp_excess_factor', 'phot_g_mean_flux', 'phot_g_mean_flux_error', 'phot_g_mean_flux_over_error', 
    # 'phot_g_mean_mag', 'phot_g_n_obs', 'phot_proc_mode', 'phot_rp_mean_flux', 'phot_rp_mean_flux_error', 
    # 'phot_rp_mean_flux_over_error', 'phot_rp_mean_mag', 'phot_rp_n_blended_transits', 'phot_rp_n_contaminated_transits',
    # 'phot_rp_n_obs', 'phot_variable_flag', 'pm', 'pmdec', 'pmdec_error', 'pmdec_pseudocolour_corr', 'pmra', 
    # 'pmra_error', 'pmra_pmdec_corr', 'pmra_pseudocolour_corr', 'pseudocolour', 'pseudocolour_error', 'ra', 
    # 'ra_dec_corr', 'ra_error', 'ra_parallax_corr', 'ra_pmdec_corr', 'ra_pmra_corr', 'ra_pseudocolour_corr', 
    # 'radial_velocity', 'radial_velocity_error', 'random_index', 'ref_epoch', 'ruwe', 'rv_amplitude_robust', 
    # 'rv_atm_param_origin', 'rv_chisq_pvalue', 'rv_expected_sig_to_noise', 'rv_method_used', 'rv_nb_deblended_transits', 
    # 'rv_nb_transits', 'rv_renormalised_gof', 'rv_template_fe_h', 'rv_template_logg', 'rv_template_teff', 
    # 'rv_time_duration', 'rv_visibility_periods_used', 'rvs_spec_sig_to_noise', 'scan_direction_mean_k1', 
    # 'scan_direction_mean_k2', 'scan_direction_mean_k3', 'scan_direction_mean_k4', 'scan_direction_strength_k1', 
    # 'scan_direction_strength_k2', 'scan_direction_strength_k3', 'scan_direction_strength_k4', 'solution_id', 
    # 'source_id', 'teff_gspphot', 'teff_gspphot_lower', 'teff_gspphot_upper', 'vbroad', 'vbroad_error', 
    # 'vbroad_nb_transits', 'visibility_periods_used'

    def __init__(self, root, keys=['parallax']):
        self.file_paths = list_hdf5_files(root)
        self._files = []

        # healpix=1216 file has bad header
        for file_path in self.file_paths:
            try:
                file = h5py.File(file_path, 'r')
                self._files.append(file)
            except Exception as err:
                print(f'{file_path}: {err}')

        # print(self._files)
        self._lengths = [len(file["source_id"]) for file in self._files]
        self.total_length = sum(self._lengths)
        self.keys = keys

    def __len__(self):
        return self.total_length

    def __getitem__(self, index: int):
        file_index = 0
        for i in range(len(self._lengths)):
            if index >= self._lengths[i]:
                index -= self._lengths[i]
            else:
                file_index = i
                break
        
        file = self._files[file_index]
        results = {
            key: file[key][index]  for key in self.keys
        }

        results['source'] = 'Gaia'
        return results

class APOGEE_SDSS_II(Dataset):
    # 7,514 pixels/spectrum, 15,152–16,944 Å (H-band), ~0.24 Å/pix (log-λ grid).
    # 3 detector chip gaps where ivar=0 (~38 zero-signal patches at patch_size=20).
    # Samples 620,342

    # Teff (K) log g (dex) [Fe/H] (dex)
    # 'ti_fe', 'logg', 'fe_h'

    # 'ak_targ', 'ak_targ_method', 'ak_wise', 'al_fe', 'al_fe_err', 'al_fe_flag', 
    # 'al_fe_spec', 'alpha_m', 'alpha_m_err', 'alt_id', 'andflag', 'andflags', 'apogee2_target1', 
    # 'apogee2_target2', 'apogee2_target3', 'apogee2_target4', 'apogee_id', 'apogee_target1', 
    # 'apogee_target2', 'apstar_id', 'aspcap_chi2', 'aspcap_grid', 'aspcap_id', 'aspcapflag', 
    # 'aspcapflags', 'c_fe', 'c_fe_err', 'c_fe_flag', 'c_fe_spec', 'ca_fe', 'ca_fe_err', 
    # 'ca_fe_flag', 'ca_fe_spec', 'ce_fe', 'ce_fe_err', 'ce_fe_flag', 'ce_fe_spec', 'chi2_grid', 
    # 'ci_fe', 'ci_fe_err', 'ci_fe_flag', 'ci_fe_spec', 'co_fe', 'co_fe_err', 'co_fe_flag', 'co_fe_spec', 
    # 'cr_fe', 'cr_fe_err', 'cr_fe_flag', 'cr_fe_spec', 'cu_fe', 'cu_fe_err', 'cu_fe_flag', 'cu_fe_spec', 
    # 'ddo51', 'ddo51_err', 'dec', 'elem_chi2', 'elemflag', 'elemfrac', 'extratarg', 'fe_h', 'fe_h_err', 
    # 'fe_h_flag', 'fe_h_spec', 'felem', 'felem_err', 'field', 'file', 'fparam', 'fparam_cov', 'fparam_grid', 
    # 'frac_badpix', 'frac_lowsnr', 'frac_sigsky', 'gaiaedr3_dr2_radial_velocity', 'gaiaedr3_dr2_radial_velocity_error', 
    # 'gaiaedr3_parallax', 'gaiaedr3_parallax_error', 'gaiaedr3_phot_bp_mean_mag', 'gaiaedr3_phot_g_mean_mag', 
    # 'gaiaedr3_phot_rp_mean_mag', 'gaiaedr3_pmdec', 'gaiaedr3_pmdec_error', 'gaiaedr3_pmra', 'gaiaedr3_pmra_error', 
    # 'gaiaedr3_r_hi_geo', 'gaiaedr3_r_hi_photogeo', 'gaiaedr3_r_lo_geo', 'gaiaedr3_r_lo_photogeo', 'gaiaedr3_r_med_geo', 
    # 'gaiaedr3_r_med_photogeo', 'gaiaedr3_source_id', 'glat', 'glon', 'h', 'h_err', 'healpix', 'irac_3_6', 'irac_3_6_err', 
    # 'irac_4_5', 'irac_4_5_err', 'irac_5_8', 'irac_5_8_err', 'irac_8_0', 'irac_8_0_err', 'j', 'j_err', 'k', 'k_err', 
    # 'k_fe', 'k_fe_err', 'k_fe_flag', 'k_fe_spec', 'location_id', 'logg', 'logg_err', 'logg_spec', 'm_h', 'm_h_err', 
    # 'max_h', 'max_jk', 'meanfib', 'member', 'memberflag', 'mg_fe', 'mg_fe_err', 'mg_fe_flag', 'mg_fe_spec', 'min_h', 
    # 'min_jk', 'mn_fe', 'mn_fe_err', 'mn_fe_flag', 'mn_fe_spec', 'n_components', 'n_fe', 'n_fe_err', 'n_fe_flag', 
    # 'n_fe_spec', 'na_fe', 'na_fe_err', 'na_fe_flag', 'na_fe_spec', 'ni_fe', 'ni_fe_err', 'ni_fe_flag', 'ni_fe_spec', 
    # 'nvisits', 'o_fe', 'o_fe_err', 'o_fe_flag', 'o_fe_spec', 'object_id', 'p_fe', 'p_fe_err', 'p_fe_flag', 
    # 'p_fe_spec', 'param', 'param_cov', 'paramflag', 'programname', 'ra', 'radial_velocity', 'restframe', 
    # 'rv_alpha', 'rv_autofwhm', 'rv_carb', 'rv_ccfwhm', 'rv_chi2', 'rv_feh', 'rv_flag', 'rv_logg', 'rv_teff',
    #  's_fe', 's_fe_err', 's_fe_flag', 's_fe_spec', 'sfd_ebv', 'si_fe', 'si_fe_err', 'si_fe_flag', 'si_fe_spec', 
    # 'sigfib', 'snr', 'snrev', 'spectrum_flux', 'spectrum_ivar', 'spectrum_lambda', 'spectrum_lsf_sigma', 
    # 'spectrum_mask', 'spectrum_pseudo_continuum_flux', 'spectrum_pseudo_continuum_ivar', 'src_h', 'starflag', 
    # 'starflags', 'survey', 'targ_4_5', 'targ_4_5_err', 'targ_pm_src', 'targ_pmdec', 'targ_pmra', 'target_id', 
    # 'targflags', 'teff', 'teff_err', 'teff_spec', 'telescope', 'ti_fe', 'ti_fe_err', 'ti_fe_flag', 'ti_fe_spec', 
    # 'tiii_fe', 'tiii_fe_err', 'tiii_fe_flag', 'tiii_fe_spec', 'v_fe', 'v_fe_err', 'v_fe_flag', 'v_fe_spec', 
    # 'verr', 'vhelio_avg', 'visit_pk', 'vmacro', 'vmicro', 'vscatter', 'vsini', 'wash_ddo51_giant_flag', 
    # 'wash_ddo51_star_flag', 'wash_m', 'wash_m_err', 'wash_t2', 'wash_t2_err', 'wise_4_5', 'wise_4_5_err', 
    # 'x_h', 'x_h_err', 'x_h_spec', 'x_m', 'x_m_err', 'x_m_spec', 'yb_fe', 'yb_fe_err', 'yb_fe_flag', 'yb_fe_spec'

    def __init__(
        self, root, # '../Datasets/apogee_sdss_ii'
        additional_keys = [
            "spectrum_lambda", "spectrum_ivar", 
            "spectrum_mask", "spectrum_lsf_sigma"
        ],
        add_dim = True
    ):
        self._files = [
            h5py.File(path) for path in list_hdf5_files(root)
        ]
        self.keys = ["spectrum_flux"] + additional_keys
        self.add_dim = add_dim

        # print(self._files)
        self._lengths = [len(file["object_id"]) for file in self._files]
        self.total_length = sum(self._lengths)

    def __len__(self):
        return self.total_length

    def __getitem__(self, index: int):
        file_index = 0
        for i in range(len(self._lengths)):
            if index >= self._lengths[i]:
                index -= self._lengths[i]
            else:
                file_index = i
                break
        
        file = self._files[file_index]

        results = {}
        for key in self.keys:
            value = file[key][index]
            dtype = torch.float32 if key != "spectrum_mask" else torch.bool 
            value = torch.tensor(value, dtype=dtype)
            if self.add_dim:
                value = value.unsqueeze(1)
            results[key] = value 

        results['source'] = 'apogee_sdss_ii'

        return results

class GALAH(Dataset):
    # GALAH DR3 — 588,571 stars, 16,384 pixels/spectrum (4 bands × 4,096 pix each).
    # 4 bands stored concatenated in the array — no inter-band zeros; gaps are wavelength discontinuities.
    # Wavelength coverage (measured from HDF5):
    #   Band B: 4,713.7–4,902.1 Å, 4,096 pix, 0.0459 Å/pix
    #   Band G: 5,649.2–5,873.1 Å, 4,096 pix, 0.0547 Å/pix
    #   Band R: 6,477.6–6,736.2 Å, 4,096 pix, 0.0630 Å/pix
    #   Band I: 7,585.4–7,886.6 Å, 4,096 pix, 0.0737 Å/pix
    # HERMES spectrograph at AAT (R~28,000–34,000 per band).
    #
    # spectrum_lsf_sigma unit: velocity sigma in m/s (NOT Å).
    # The MultimodalUniverse build script (data/galah/build_parent_sample.py) fits a Gaussian
    # to the per-CCD resolution profile and stores the result as a velocity sigma derived
    # from the HERMES resolution maps. Verified: B band σ_v~4368 m/s → R_FWHM~29,000;
    # G band σ_v~3796 m/s → R_FWHM~33,600. R/I bands have failed fits (−1 or 0) and are
    # zeroed out here. Conversion applied in __getitem__: σ_Å = σ_v/c × λ.

    _C_MS = 3e8  # speed of light in m/s

    def __init__(
        self, root,
        additional_keys = [
            "spectrum_lambda", "spectrum_ivar",
            "spectrum_lsf_sigma"
        ],
        add_dim = True
    ):
        self.file_paths = list_hdf5_files(root)
        self._files = [
            h5py.File(path, 'r') for path in self.file_paths
        ]
        if len(self._files) == 0:
            print(f'Warning. No files found in {root}')
        self.keys = ["spectrum_flux"] + additional_keys
        self.add_dim = add_dim

        self._lengths = [len(file["object_id"]) for file in self._files]
        self.total_length = sum(self._lengths)

    def __len__(self):
        return self.total_length

    def __getitem__(self, index: int):
        file_index = 0
        for i in range(len(self._lengths)):
            if index >= self._lengths[i]:
                index -= self._lengths[i]
            else:
                file_index = i
                break

        file = self._files[file_index]

        results = {}
        for key in self.keys:
            value = torch.tensor(file[key][index], dtype=torch.float32)
            if self.add_dim:
                value = value.unsqueeze(1)
            results[key] = value

        # Convert spectrum_lsf_sigma from m/s to Å: σ_Å = σ_v/c × λ
        # Negative values (failed curve_fit in build script, stored as -1) are clamped to 0.
        if 'spectrum_lsf_sigma' in results and 'spectrum_lambda' in results:
            sigma_v = results['spectrum_lsf_sigma'].clamp(min=0.0)
            results['spectrum_lsf_sigma'] = sigma_v / self._C_MS * results['spectrum_lambda']

        results['source'] = 'galah'
        return results


_APOGEE_TARGET_HDF5_KEYS = {'TEFF': 'teff', 'LOGG': 'logg', 'FEH': 'fe_h'}

class APOGEEParameters(Dataset):
    def __init__(
        self, root,
        targets = ['TEFF', 'LOGG', 'FEH'],
        additional_keys = [
            "spectrum_lambda", "spectrum_ivar",
            "spectrum_mask", "spectrum_lsf_sigma"
        ],
        add_dim = True
    ):
        self.file_paths = list_hdf5_files(root)
        self._files = [
            h5py.File(path, 'r') for path in self.file_paths
        ]
        self.keys = ["spectrum_flux"] + additional_keys
        self.add_dim = add_dim
        self.targets = targets

        self._lengths = [len(file["object_id"]) for file in self._files]

        # Build valid index list: exclude rows with NaN in any target column.
        hdf5_keys = [_APOGEE_TARGET_HDF5_KEYS[t] for t in targets]
        self._valid_indices = []
        for fi, file in enumerate(self._files):
            arr = np.stack([file[k][:] for k in hdf5_keys], axis=1)  # (N, n_targets)
            valid_rows = np.where(~np.isnan(arr).any(axis=1))[0]
            self._valid_indices.extend((fi, int(j)) for j in valid_rows)
        self.total_length = len(self._valid_indices)

    def __len__(self):
        return self.total_length

    def __getitem__(self, index: int):
        file_index, index = self._valid_indices[index]
        file = self._files[file_index]

        results = {}
        for key in self.keys:
            value = file[key][index]
            dtype = torch.float32 if key != "spectrum_mask" else torch.bool
            value = torch.tensor(value, dtype=dtype)
            if self.add_dim:
                value = value.unsqueeze(1)
            results[key] = value

        # Load stellar parameters — expose both individual keys and 'target' list
        results['target'] = torch.tensor(
            [float(file[_APOGEE_TARGET_HDF5_KEYS[t]][index]) for t in self.targets],
            dtype=torch.float32,
        )
        for t in self.targets:
            results[t] = torch.tensor(float(file[_APOGEE_TARGET_HDF5_KEYS[t]][index]), dtype=torch.float32)

        results['source'] = 'apogee'

        return results


class GALAHParameters(GALAH):
    """GALAH spectra (same preprocessing as the pretraining GALAH class) with stellar labels.

    Rows with a NaN label or a nonzero GALAH quality flag (flag_sp, flag_fe_h) are excluded.
    Checkpoints pretrained before GALAH was added to the pretraining loader have not seen this survey.
    """
    def __init__(self, root, targets=['TEFF', 'LOGG', 'FEH'], **kwargs):
        super().__init__(root, **kwargs)
        self.targets = targets
        hdf5_keys = [_APOGEE_TARGET_HDF5_KEYS[t] for t in targets]
        self._valid_indices = []  # (global index into GALAH, file index, row)
        offset = 0
        for fi, file in enumerate(self._files):
            arr = np.stack([file[k][:] for k in hdf5_keys], axis=1)
            ok = ~np.isnan(arr).any(axis=1) & (file['flag_sp'][:] == 0) & (file['flag_fe_h'][:] == 0)
            self._valid_indices.extend((offset + int(j), fi, int(j)) for j in np.where(ok)[0])
            offset += self._lengths[fi]
        self.total_length = len(self._valid_indices)

    def __getitem__(self, index: int):
        global_index, file_index, row = self._valid_indices[index]
        results = super().__getitem__(global_index)
        file = self._files[file_index]
        results['target'] = torch.tensor(
            [float(file[_APOGEE_TARGET_HDF5_KEYS[t]][row]) for t in self.targets], dtype=torch.float32,
        )
        for t in self.targets:
            results[t] = torch.tensor(float(file[_APOGEE_TARGET_HDF5_KEYS[t]][row]), dtype=torch.float32)
        return results
