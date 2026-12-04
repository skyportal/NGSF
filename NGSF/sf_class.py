import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import interpolate
from scipy.ndimage import gaussian_filter1d

import NGSF_version
from NGSF.error_routines import linear_error, savitzky_golay
from NGSF.get_metadata import Metadata
from NGSF.Header_Binnings import kill_header, kill_header_and_bin
from NGSF.params import Parameters
from NGSF.SF_functions import Alam, all_parameter_space, mask_gal_lines, remove_telluric
from NGSF.spectral_diagnostics import compute_spectral_diagnostics

try:
    configfile = os.environ["NGSFCONFIG"]
except KeyError:
    configfile = os.path.join(NGSF_version.CONFIG_DIR, "parameters.json")
with open(configfile) as config_file:
    ngsf_cfg = json.load(config_file)

ngsf_cfg["object_to_fit"] = sys.argv[1]
z = float(sys.argv[2])
wav_min = float(sys.argv[3])
wav_max = float(sys.argv[4])
ngsf_cfg["lower_lam"] = wav_min
ngsf_cfg["upper_lam"] = wav_max


if z != 100:
    ngsf_cfg["use_exact_z"] = 1
    ngsf_cfg["z_exact"] = z
    ngsf_cfg["mask_galaxy_lines"] = 1
    ngsf_cfg["saving_results_path"] = str(ngsf_cfg["pkg_dir"] + "fit_results_z/")

elif z == 100:
    ngsf_cfg["use_exact_z"] = 0
    # A free scan has no fitted redshift to place host lines at, so masking is
    # only possible when the caller supplies one (e.g. the catalog value). This
    # is the pass that measures z, and the ten host emission lines are absent
    # from every SN template, so leaving them in puts a large unexplained
    # residual right where the redshift is being decided.
    ngsf_cfg["mask_galaxy_lines"] = 1 if ngsf_cfg.get("mask_host_lines_z") is not None else 0
    ngsf_cfg["saving_results_path"] = str(ngsf_cfg["pkg_dir"] + "fit_results/")


parameters = Parameters(ngsf_cfg)


class Superfit:
    def __init__(self):
        parameters.calc_lam()
        self.original_path_name = parameters.object_to_fit
        self.name = os.path.basename(self.original_path_name)
        self.name_no_extension = self.name[: self.name.rfind(".")]
        self.bank_dir = parameters.bank_dir

        self.spectrum = kill_header(self.original_path_name)

        obj_original_res = self.spectrum[:, 0][-1] - self.spectrum[:, 0][-2]

        how_many_bins = 0

        if obj_original_res > 10:
            how_many_bins = +(self.spectrum[:, 0][-1] - self.spectrum[:, 0][0]) / 30

        elif obj_original_res <= 10:
            how_many_bins = +(self.spectrum[:, 0][-1] - self.spectrum[:, 0][0]) / 10

        # Check if spectrum is short

        if how_many_bins < 35:
            raise TypeError("This spectrum is too short to fit!")

        self.lamda, self.flux = self.spectrum[:, 0], self.spectrum[:, 1]
        self.raw_lamda = self.spectrum[:, 0].copy()
        self.raw_flux = self.spectrum[:, 1].copy()

        self.binned_name = os.path.join(
            parameters.save_results_path, self.name_no_extension + "_binned.ascii"
        )
        self.results_name = os.path.join(parameters.save_results_path, self.name_no_extension)

        self.results_path = self.results_name + ".csv"
        self.results = None

        # An explicit masking redshift wins; otherwise the fit's own exact z.
        self.host_lines_z = (
            parameters.mask_host_lines_z
            if parameters.mask_host_lines_z is not None
            else parameters.redshift
        )

        object_spec = None
        if parameters.mask_galaxy_lines == 1 and parameters.mask_telluric == 1:
            object_spec = mask_gal_lines(self.spectrum, self.host_lines_z)
            object_spec = remove_telluric(object_spec)
        if parameters.mask_galaxy_lines == 1 and parameters.mask_telluric == 0:
            object_spec = mask_gal_lines(self.spectrum, self.host_lines_z)
        if parameters.mask_galaxy_lines == 0 and parameters.mask_telluric == 1:
            object_spec = remove_telluric(self.spectrum)
        if parameters.mask_galaxy_lines == 0 and parameters.mask_telluric == 0:
            object_spec = self.spectrum.copy()

        self.flux_scale = float(np.nanmedian(object_spec[:, 1]))
        object_spec[:, 1] = object_spec[:, 1] / self.flux_scale

        int_obj = interpolate.interp1d(
            object_spec[:, 0], object_spec[:, 1], bounds_error=False, fill_value="nan"
        )
        self.int_obj = int_obj(parameters.lam)

        self.metadata = Metadata()

        # Make json file with the used parameters
        parfile = os.path.join(
            parameters.save_results_path, self.name_no_extension + "_pars_used.json"
        )
        with open(parfile, "w") as fp:
            json.dump(ngsf_cfg, fp)
        print(f"\nParameters used written to: {parfile}")

    def plot(self):

        plt.figure(figsize=(7 * np.sqrt(2), 7))
        plt.title(str(self.name), fontsize=17)
        plt.ylabel("Flux", fontsize=16)
        plt.xlabel("Lamda", fontsize=16)
        plt.plot(self.lamda, self.flux, "k")

    def mask_telluric(self):

        masked_spectrum = remove_telluric(self.spectrum)
        plt.figure(figsize=(7 * np.sqrt(2), 7))
        plt.title("Masked Telluric for " + str(self.name), fontsize=17)
        plt.ylabel("Flux", fontsize=16)
        plt.xlabel("Lamda", fontsize=16)
        plt.plot(masked_spectrum[:, 0], masked_spectrum[:, 1], "k")

    def mask_galaxy_lines(self):

        if parameters.use_exact_z != 1:
            raise Exception(
                "Make sure to pick an exact value for z in order to mask the "
                "host lines accordingly!"
            )
        else:
            data = mask_gal_lines(self.spectrum, z_obj=parameters.redshift[0])
            plt.figure(figsize=(7 * np.sqrt(2), 7))
            plt.ylabel("Flux arbitrary", fontsize=14)
            plt.xlabel("Lamda", fontsize=14)
            plt.title(
                "Galaxy lines masked at z=" + str(parameters.redshift[0]),
                fontsize=15,
                fontweight="bold",
            )
            plt.plot(self.lamda, self.flux / np.median(self.flux), "r", label=str(self.name))
            plt.plot(
                data[:, 0],
                data[:, 1] / np.median(data[:, 1]),
                "b",
                label="Masked object",
            )
            plt.legend(framealpha=1, frameon=True, fontsize=12)
            # plt.savefig(str(self.name) + '_masked.pdf' )

    def sg_error(self):

        data = self.spectrum
        error = savitzky_golay(self.spectrum)[:, 1]

        plt.figure(figsize=(7 * np.sqrt(2), 7))
        plt.ylabel("Flux arbitrary", fontsize=14)
        plt.xlabel("Lamda", fontsize=14)
        plt.title("Savitzky-Golay error estimation", fontsize=15, fontweight="bold")
        plt.fill_between(
            data[:, 0],
            data[:, 1] / np.median(data[:, 1]) - error,
            data[:, 1] / np.median(data[:, 1]) + error,
            color="#FF4500",
            label="error",
        )
        plt.plot(data[:, 0], data[:, 1] / np.median(data[:, 1]), "k", label=str(self.name))
        plt.legend(framealpha=1, frameon=True, fontsize=12)
        # plt.savefig(str(self.name) + '_sg.pdf' )

    def linear_error(self):

        data = self.spectrum
        error = linear_error(self.spectrum)[:, 1]

        plt.figure(figsize=(7 * np.sqrt(2), 7))
        plt.ylabel("Flux arbitrary", fontsize=14)
        plt.xlabel("Lamda", fontsize=14)
        plt.title("Linear error estimation", fontsize=15, fontweight="bold")
        plt.fill_between(
            data[:, 0],
            (data[:, 1] - error) / np.median(data[:, 1]),
            (data[:, 1] + error) / np.median(data[:, 1]),
            color="#03AC13",
            label="error",
        )
        plt.plot(data[:, 0], data[:, 1] / np.median(data[:, 1]), "k", label=str(self.name))
        plt.legend(framealpha=1, frameon=True, fontsize=12)

    def mask_gal_lines_and_telluric(self):

        data_masked = mask_gal_lines(self.name, z_obj=parameters.redshift)
        masked_spectrum = remove_telluric(data_masked)

        plt.figure(figsize=(7 * np.sqrt(2), 7))
        plt.title("Masked Telluric and Galaxy lines", fontsize=17)
        plt.ylabel("Flux", fontsize=16)
        plt.xlabel("Lamda", fontsize=16)
        plt.plot(masked_spectrum[:, 0], masked_spectrum[:, 1], "k", label=str(self.name))
        plt.legend(framealpha=1, frameon=True, fontsize=12)

    def superfit(self):

        try:
            print(
                f"Running optimization for spectrum file: {self.name}\n"
                f"With resolution = {parameters.resolution} A, from {parameters.lower} to {parameters.upper} A"
            )

            kill_header_and_bin(
                self.original_path_name,
                parameters.resolution,
                save_bin=self.binned_name,
            )

            all_parameter_space(
                self.int_obj,
                parameters.redshift,
                parameters.extconstant,
                parameters.templates_sn_trunc,
                parameters.templates_gal_trunc,
                parameters.lam,
                parameters.resolution,
                parameters.iterations,
                kind=parameters.kind,
                original=self.binned_name,
                save=self.results_name,
                show=parameters.show,
                minimum_overlap=parameters.minimum_overlap,
                continuum_width=parameters.continuum_width,
                continuum_order=parameters.continuum_order,
            )

        except Exception:
            resolution = 30
            print(f"NGSF failed. Retrying for resolution = {resolution} Å")

            kill_header_and_bin(self.original_path_name, resolution, save_bin=self.binned_name)

            all_parameter_space(
                self.int_obj,
                parameters.redshift,
                parameters.extconstant,
                parameters.templates_sn_trunc,
                parameters.templates_gal_trunc,
                parameters.lam,
                resolution,
                parameters.iterations,
                kind=parameters.kind,
                original=self.binned_name,
                save=self.results_name,
                show=parameters.show,
                minimum_overlap=parameters.minimum_overlap,
                continuum_width=parameters.continuum_width,
                continuum_order=parameters.continuum_order,
            )

        self.results = pd.read_csv(self.results_path)

        result_number = 0

        if parameters.n > len(self.results):
            result_number = result_number + len(self.results)

        elif len(self.results) >= parameters.n:
            result_number = result_number + parameters.n

        for j in range(result_number):
            print(f"Outputting result {j}")

            row = self.results.iloc[j]

            hg_name = row["GALAXY"]
            short_name = row["SN"]
            bb = row["CONST_SN"]
            dd = row["CONST_GAL"]
            z = row["Z"]
            extmag = row["A_v"]
            sn_cont = row["Frac(SN)"]

            # Get all names from the dictionary
            full_names = [str(x) for x in self.metadata.shorhand_dict.keys()]
            short_names = [str(x) for x in self.metadata.shorhand_dict.values()]

            # print(full_names)

            subtype = ""
            sn_best_fullname = ""
            for i in range(0, len(short_names)):
                if str(short_names[i]) == str(short_name):
                    sn_best_fullname = full_names[i]
                    sn_short_name = short_names[i]
                    idx = sn_short_name.rfind("/")
                    subtype = sn_short_name[:idx]

            int_obj = self.int_obj

            sn_name = os.path.join(
                parameters.bank_dir, "binnings", "10A", "sne", subtype, sn_best_fullname
            )
            hg_name = os.path.join(parameters.bank_dir, "binnings", "10A", "gal", hg_name)

            # print(sn_name)

            nova = kill_header(sn_name)
            nova[:, 1] = nova[:, 1] / np.nanmedian(nova[:, 1])

            host = np.loadtxt(hg_name)
            host[:, 1] = host[:, 1] / np.nanmedian(host[:, 1])

            # Interpolate supernova and host galaxy
            # redshifted_nova   =  nova[:,0]*(z+1)
            # extinct_nova      =  nova[:,1]*10**(-0.4*extmag *
            # Alam(nova[:,0]))/(1+z)

            # reshifted_host    =  host[:,0]*(z+1)
            # reshifted_hostf   =  host[:,1]/(z+1)

            redshifted_nova = nova[:, 0] * (z + 1)
            extinct_nova = nova[:, 1] * 10 ** (-0.4 * extmag * Alam(nova[:, 0])) / (z + 1)

            reshifted_host = host[:, 0] * (z + 1)
            reshifted_hostf = host[:, 1] / (z + 1)

            nova_int = interpolate.interp1d(
                redshifted_nova, extinct_nova, bounds_error=False, fill_value="nan"
            )
            host_int = interpolate.interp1d(
                reshifted_host, reshifted_hostf, bounds_error=False, fill_value="nan"
            )
            host_nova = bb * nova_int(parameters.lam) + dd * host_int(parameters.lam)

            sn_type = short_name[: short_name.find("/")]
            hg_name = hg_name[hg_name.rfind("/") + 1 :]
            subclass = short_name[short_name.find("/") + 1 : short_name.rfind("/")]
            phase = str(short_name[short_name.rfind(":") + 1 : -1])

            plt.figure(figsize=(8 * np.sqrt(2), 8))
            plt.plot(parameters.lam, int_obj, "r", label="Input object: " + self.name)
            plt.plot(
                parameters.lam,
                host_nova,
                "g",
                label="SN: "
                + sn_type
                + " - "
                + subclass
                + " - Phase: "
                + phase
                + "\nHost: "
                + str(hg_name)
                + f"\nSN contrib: {100 * sn_cont: .1f}%",
            )
            plt.legend(framealpha=1, frameon=True, fontsize=12)
            plt.ylabel("Flux arbitrary", fontsize=14)
            plt.xlabel("Lamda", fontsize=14)
            plt.title("Best fit for z = " + str(z), fontsize=15, fontweight="bold")

            if parameters.show_plot_png:
                plt.savefig(self.results_name + "_ngsf" + str(j) + ".png")
            else:
                plt.savefig(self.results_name + "_ngsf" + str(j) + ".pdf")

            # The plotted model as data, so callers can overlay the fit on the
            # observed spectrum instead of only showing the rendered plot.
            # Outside the branch above: the data is wanted whatever the plot format.
            np.savetxt(
                self.results_name + "_ngsf" + str(j) + "_model.txt",
                np.column_stack([parameters.lam, host_nova]),
                header="wavelength(A) model_flux",
            )

            if parameters.compute_diagnostics:
                try:
                    host_raw = None
                    if dd > 0 and np.isfinite(self.flux_scale) and self.flux_scale > 0:
                        host_raw = dd * host_int(self.raw_lamda) * self.flux_scale
                    diagnostics = compute_spectral_diagnostics(
                        lam_obs=self.raw_lamda,
                        flux_obs=self.raw_flux,
                        redshift=float(z),
                        sn_type=sn_type,
                        host_flux_obs=host_raw,
                        mask_telluric=bool(parameters.mask_telluric),
                    )
                    diag_path = self.results_name + "_ngsf" + str(j) + "_diagnostics.json"
                    with open(diag_path, "w") as fp:
                        json.dump(diagnostics, fp, indent=2)
                except Exception as exc:  # noqa: BLE001 — diagnostics must never fail a fit
                    print(f"Warning: spectral diagnostics failed for match {j}: {exc}")

            if parameters.show == 1:
                plt.show()

    def results(self):

        if os.path.isfile(self.results_path):
            results = self.results
        else:
            raise Exception("Do the superfit! <( @_@)> ")

        return results

    def any_result(self, j):

        row = self.results.iloc[j]

        hg_name = row["GALAXY"]
        short_name = row["SN"]
        bb = row["CONST_SN"]
        dd = row["CONST_GAL"]
        z = row["Z"]
        extmag = row["A_v"]
        sn_cont = row["Frac(SN)"]

        # Get all names from the dictionary
        full_names = [str(x) for x in self.metadata.shorhand_dict.keys()]
        short_names = [str(x) for x in self.metadata.shorhand_dict.values()]

        subtype = None
        sn_best_fullname = None
        for i in range(0, len(short_names)):
            if str(short_names[i]) == str(short_name):
                sn_best_fullname = full_names[i]
                sn_short_name = short_names[i]
                idx = sn_short_name.rfind("/")
                subtype = sn_short_name[:idx]

        int_obj = self.int_obj

        sn_name = os.path.join(self.bank_dir, "binnings", "10A", "sne", subtype, sn_best_fullname)
        hg_name = os.path.join(self.bank_dir, "binnings", "10A", "gal", hg_name)

        nova = kill_header(sn_name)
        nova[:, 1] = nova[:, 1] / np.nanmedian(nova[:, 1])

        host = np.loadtxt(hg_name)
        host[:, 1] = host[:, 1] / np.nanmedian(host[:, 1])

        # Interpolate supernova and host galaxy
        redshifted_nova = nova[:, 0] * (z + 1)
        extinct_nova = nova[:, 1] * 10 ** (-0.4 * extmag * Alam(nova[:, 0])) / (z + 1)

        reshifted_host = host[:, 0] * (z + 1)
        reshifted_hostf = host[:, 1] / (z + 1)

        nova_int = interpolate.interp1d(
            redshifted_nova, extinct_nova, bounds_error=False, fill_value="nan"
        )
        host_int = interpolate.interp1d(
            reshifted_host, reshifted_hostf, bounds_error=False, fill_value="nan"
        )
        host_nova = bb * nova_int(parameters.lam) + dd * host_int(parameters.lam)

        sn_type = short_name[: short_name.find("/")]
        hg_name = hg_name[hg_name.rfind("/") + 1 :]
        subclass = short_name[short_name.find("/") + 1 : short_name.rfind("/")]
        phase = str(short_name[short_name.rfind(":") + 1 : -1])
        plt.figure(figsize=(8 * np.sqrt(2), 8))
        plt.plot(parameters.lam, int_obj, "r", label="Input object: " + self.name)
        plt.plot(
            parameters.lam,
            host_nova,
            "g",
            label="SN: "
            + sn_type
            + " - "
            + subclass
            + " - Phase: "
            + phase
            + "\nHost: "
            + str(hg_name)
            + f"\nSN contrib: {100 * sn_cont: .1f}%",
        )
        plt.legend(framealpha=1, frameon=True, fontsize=12)
        plt.ylabel("Flux arbitrary", fontsize=14)
        plt.xlabel("Lamda", fontsize=14)
        plt.title("Best fit for z = " + str(z), fontsize=15, fontweight="bold")

        if parameters.show_plot_png:
            plt.savefig(self.results_name + "_" + str(j) + ".png")
        else:
            plt.savefig(self.results_name + "_" + str(j) + ".pdf")

        if parameters.show == 1:
            plt.show()

    def convolution(self):

        obj_res = 100

        obj_med = np.median(self.lamda)
        width = obj_med / obj_res
        sig = width / (2 * np.sqrt(2 * np.log(2)))

        filtered = gaussian_filter1d(self.flux, sig)
        plt.plot(self.lamda, filtered)
