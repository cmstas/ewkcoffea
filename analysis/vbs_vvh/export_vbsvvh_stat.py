# Export the ABCD regions of a channel to the vbsvvh-stat inputs (shapes.root + channel.yaml + result.yaml),
# with the whole run as one summed era ("Run2" or "Run3", see vbsvvh-stat INPUTS.md).
#
# The regions are the processor's own categories <cat>_A ... <cat>_D (cut at its ABCD_WP), read from a 1d hist of
# SYST_1D_VARS, so the inputs cannot get out of sync with the processor. From the pkl of one processor run on all
# samples with --do-systs:
#   - Signal: one process per hypothesis, its nominal and Up/Down, and the PDF (pdf_Higgs_qqbar) from the Hessian
#     members pdf_1 ... pdf_100
#   - bkg: the MC of the ABCD backgrounds (for reference, the closure is the data-driven one)
#   - data_obs: data in B, C, D; region A is written as 0 (blinded) unless --unblind-a
#   - result.yaml: the vbsvvh-stat result config of the folder, with the data-driven ABCD closure (HIG-24-003, the
#     data_driven_closure of do_abcd_scan.py) of the working point, measured in the nominal 2d data plane:
#       vbsvvh-stat run <folder>/result.yaml
#     If the working point has no data-driven closure (not enough data in the sidebands), nothing is written
#
# Every systematic is one nuisance for the whole run (named with the energy tag where CMS splits it per era, e.g.
# CMS_scale_j_Absolute_13TeV), except the b-tag uncorrelated ones, which the processor fills per era
#
#   python export_vbsvvh_stat.py --pkl histos/vvh_3l_r2_v5_all.pkl.gz -o vbsvvh_stat_inputs/UF3l_Run2_v5
#   python export_vbsvvh_stat.py --pkl histos/vvh_2l_r2_all.pkl.gz -c 2lH -o vbsvvh_stat_inputs/UF2l_Run2
#
# To use another working point: set it in ABCD_WP in analysis_processor_semilep.py and rerun the processor

import argparse
import copy
import gzip
import os
import pickle
import sys

import hist
import numpy as np
import uproot
import yaml

import ewkcoffea.modules.plotting_tools as plt_tools
import check_vvh_hists as cvh
from do_abcd_scan import closure_at_cuts, cut_index, CLOSURE_MIN_STEPS
from analysis_processor_semilep import ABCD_WP

# Signal hypotheses: vbsvvh-stat name -> coupling tag in the process names
SIGNALS = {
    "Signal_C2V_1p0_C3_1p0"  : "c2v1p0_c3_1p0",
    "Signal_C2V_1p5_C3_1p0"  : "c2v1p5_c3_1p0",
    "Signal_C2V_1p0_C3_10p0" : "c2v1p0_c3_10p0",
}
# Channels: the processor's region categories (<cat>_A ... _D), the 1d hist read for them (any hist of SYST_1D_VARS
# filled in them, its full range), the 2d plane of the data-driven closure (ABCD_WP key = channel name), and the
# default channel tag in vbsvvh-stat
CHANNELS = {
    "3lChsum3" : {"cat" : "3l_chsum3",                      "hist" : "dnn_score_3lChsum3", "plane" : "abcd2d_3lChsum3", "tag" : "UF3l"},
    "3lChsum1" : {"cat" : "3l_chsum1_mjj500",               "hist" : "dnn_score_3lChsum1", "plane" : "abcd2d_3lChsum1", "tag" : "UF3l"},
    "2lH"      : {"cat" : "2lOSSF_nFJ1_massHi_Zp5Hp5VBSp5", "hist" : "dnn_score_2lH",      "plane" : "abcd2d_2lH",      "tag" : "UF2l"},
}
# Backgrounds estimated with the ABCD method (as in do_abcd_scan)
ABCD_BKGS = ["ttbar", "single-t", "ttX", "rare-top", "DY", "VV", "ewkVV", "VH", "VVV"]
# Processor era token -> vbsvvh-stat era tag
ERA_TAG = {"2024Prompt": "2024"}
RUN_TAG = {"r2": "Run2", "r3": "Run3"}
ENERGY = {"r2": "13TeV", "r3": "13p6TeV"}
# PDF nuisance (NNPDF3.1 Hessian members filled by the processor as layers pdf_1 ... pdf_100)
PDF_NAME = "pdf_Higgs_qqbar"


# vbsvvh-stat (nuisances.yaml) name of a processor systematic layer name (without Up/Down)
def stat_name(src, run):
    base, _, era = src.rpartition("_") if src.rpartition("_")[2] in ("2016preVFP", "2016postVFP", "2017", "2018", "2024Prompt", "2025") else (src, "", "")
    era = ERA_TAG.get(era, era)
    if base.startswith("btag_"):
        name = {"btag_HF_correlated": "CMS_btag_fixedWP_bc_correlated", "btag_LF_correlated": "CMS_btag_fixedWP_light_correlated",
                "btag_HF_uncorrelated": "CMS_btag_fixedWP_bc_uncorrelated", "btag_LF_uncorrelated": "CMS_btag_fixedWP_light_uncorrelated"}[base]
    elif base.startswith("jes"):
        name = "CMS_scale_j_" + base[len("jes"):].removesuffix("Year")
        # A Year source kept as one nuisance for the whole run takes the energy tag
        if base.endswith("Year") and not era: name += f"_{ENERGY[run]}"
    else:
        name = {"eleSF": "CMS_eff_e", "muoSF": "CMS_eff_m", "l1prefiring": "CMS_l1_ecal_prefiring", "pileup": f"CMS_pileup_{ENERGY[run]}",
                "jer": f"CMS_res_j_{ENERGY[run]}", "metuncl": "CMS_scale_met_unclustered_energy" + ("" if era else f"_{ENERGY[run]}"),
                "PSFSR": "ps_fsr", "PSISR": "ps_isr",
                "muF": "QCDscale_fac_vbsvvh", "muR": "QCDscale_ren_vbsvvh"}[base]
    return f"{name}_{era}" if era else name


# (value, variance) per region from the 1d hist of the region categories <cat>_A ... <cat>_D (summed over lepflav and
# the variable, with the flow bins: None values are filled as -1)
def region_yields(h1d, cat, systematic="nominal"):
    out = {}
    for r in "ABCD":
        v = h1d[{"category": f"{cat}_{r}", "systematic": systematic}].sum(flow=True)
        out[r] = (v.value, v.variance)
    return out


def th1(value, variance):
    h = hist.Hist(hist.axis.Regular(1, 0, 1), storage=hist.storage.Weight())
    h.view()["value"], h.view()["variance"] = [value], [variance]
    return h


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", required=True, help="Pkl of the processor run on all samples (data, bkg MC, signal) with --do-systs")
    parser.add_argument("-r", "--run", default="r2", choices=["r2", "r3"])
    parser.add_argument("-c", "--channel", default="3lChsum3", choices=list(CHANNELS), help="The ABCD channel (its regions are the processor's <cat>_A..._D, at its ABCD_WP)")
    parser.add_argument("-t", "--tag", default=None, help="Channel tag in vbsvvh-stat (default: UF3l for the 3l channels, UF2l for 2lH)")
    parser.add_argument("-o", "--out-dir", required=True)
    parser.add_argument("--unblind-a", action="store_true", help="Write the data in region A (default: 0, blinded)")
    args = parser.parse_args()
    ch = CHANNELS[args.channel]
    if args.tag is None: args.tag = ch["tag"]
    cat = ch["cat"]
    run_tag = RUN_TAG[args.run]
    x_cut, y_cut = ABCD_WP[args.channel][args.run]["x_cut"], ABCD_WP[args.channel][args.run]["y_cut"]
    grp_dict = copy.deepcopy(cvh.GRP_DICT_FULL_R2 if args.run == "r2" else cvh.GRP_DICT_FULL_R3)

    # The region categories (1d) and the 2d plane, from the one pkl (read once)
    histo_dict = pickle.load(gzip.open(args.pkl))
    h = histo_dict[ch["hist"]][{"category": [f"{cat}_{r}" for r in "ABCD"]}]
    plane = histo_dict[ch["plane"]][{"category": cat}]
    del histo_dict
    plane = plt_tools.group(plane, "process", "process_grp", grp_dict)

    # Data-driven closure of the working point, in the nominal 2d data plane
    dat_plane = plane[{"process_grp": "Data"}]
    x_edges, y_edges = dat_plane.axes[0].edges, dat_plane.axes[1].edges
    closure = closure_at_cuts(dat_plane.values(flow=False), x_edges, y_edges, x_cut, y_cut)
    if closure["delta"] is None:
        sys.exit(f"No data-driven closure for {args.channel} {args.run} at x > {x_cut}, y > {y_cut} (no scheme with {CLOSURE_MIN_STEPS} "
                 f"steps with enough data: {closure['per_scheme']}), the inputs are not written")

    # Signal, with its systematic layers
    out = {}  # "<run>/<region>/<process>[__<nuisance>Up|Down]" -> (value, variance)
    for name, tag in SIGNALS.items():
        hs = h[{"process": [p for p in h.axes["process"] if p.endswith(tag)]}][{"process": sum}]
        nom = region_yields(hs, cat)
        for r in "ABCD": out[f"{run_tag}/{r}/{name}"] = nom[r]
        for src in sorted({s[:-2] for s in hs.axes["systematic"] if s.endswith("Up")}):
            for d in ("Up", "Down"):
                var = region_yields(hs, cat, src+d)
                for r in "ABCD": out[f"{run_tag}/{r}/{name}__{stat_name(src, args.run)}{d}"] = (var[r][0], nom[r][1])
        # PDF, per region: kappa = 1 + sqrt(sum_i (Y_i - Y_0)^2) / Y_0 over the Hessian members, symmetric (Up = Y_0 kappa, Down = Y_0 / kappa)
        pdf_layers = [s for s in hs.axes["systematic"] if s.startswith("pdf_") and s[len("pdf_"):].isdigit()]
        if pdf_layers:
            members = [region_yields(hs, cat, s) for s in pdf_layers]
            for r in "ABCD":
                y0 = nom[r][0]
                if y0 <= 0: continue
                kappa = 1 + np.sqrt(sum((m[r][0] - y0)**2 for m in members)) / y0
                out[f"{run_tag}/{r}/{name}__{PDF_NAME}Up"] = (y0 * kappa, nom[r][1])
                out[f"{run_tag}/{r}/{name}__{PDF_NAME}Down"] = (y0 / kappa, nom[r][1])

    # ABCD background MC and data (nominal)
    h_nom = plt_tools.group(h, "process", "process_grp", grp_dict)
    bkg = region_yields(h_nom[{"process_grp": ABCD_BKGS}][{"process_grp": sum}], cat)
    dat = region_yields(h_nom[{"process_grp": "Data"}], cat)
    # Sync check: the data in B, C, D of the region categories and of the 2d plane cut at ABCD_WP (A = x >= x_cut and y >= y_cut)
    ix, iy = cut_index(x_edges, x_cut), cut_index(y_edges, y_cut)
    dat_2d = {"B": dat_plane[:ix, iy:], "C": dat_plane[ix:, :iy], "D": dat_plane[:ix, :iy]}
    for r, h2 in dat_2d.items():
        if not np.isclose(h2.sum(flow=False).value, dat[r][0]):
            sys.exit(f"Data in {r}: {dat[r][0]} in {cat}_{r}, {h2.sum(flow=False).value} in {ch['plane']} at ABCD_WP x > {x_cut}, y > {y_cut}: "
                     "the pkl was not made with this ABCD_WP")
    for r in "ABCD":
        out[f"{run_tag}/{r}/bkg"] = bkg[r]
        n_dat = dat[r][0] if (r != "A" or args.unblind_a) else 0.0
        out[f"{run_tag}/{r}/data_obs"] = (n_dat, n_dat)

    os.makedirs(args.out_dir, exist_ok=True)
    with uproot.recreate(os.path.join(args.out_dir, "shapes.root")) as f:
        for key, (value, variance) in out.items():
            f[key] = th1(value, variance)
    channel = {
        "channel": args.tag,
        "abcd": {"background": "bkg", "A": "A", "B": "B", "C": "C", "D": "D"},
        "provenance": {"pkl": os.path.abspath(args.pkl), "hist": ch["hist"],
                       "regions": f"processor categories {cat}_A ... {cat}_D, ABCD_WP x_cut {x_cut}, y_cut {y_cut}",
                       "abcd_bkgs": ABCD_BKGS, "region_A_data": "unblinded" if args.unblind_a else "0 (blinded)",
                       "abcd_closure": {**closure, "source": f"data-driven (HIG-24-003), data_driven_closure of do_abcd_scan.py in {ch['plane']}"}},
    }
    with open(os.path.join(args.out_dir, "channel.yaml"), "w") as f:
        yaml.safe_dump(channel, f, sort_keys=False)
    # The vbsvvh-stat result config of this folder
    result = {"name": f"{args.tag}_{run_tag}_{os.path.basename(os.path.normpath(args.out_dir))}",
              "channels": {args.tag: {"input": os.path.abspath(os.path.join(args.out_dir, "channel.yaml"))}},
              "signals": list(SIGNALS), "fits": {run_tag: [run_tag]},
              "closure": {args.tag: {run_tag: closure["delta"]}}}
    with open(os.path.join(args.out_dir, "result.yaml"), "w") as f:
        yaml.safe_dump(result, f, sort_keys=False, default_flow_style=None)

    print(f"Wrote {len(out)} histograms to {args.out_dir}/shapes.root ({cat}_A..._D, ABCD_WP x > {x_cut}, y > {y_cut})")
    for r in "ABCD":
        print(f"  {r}: signal SM {out[f'{run_tag}/{r}/Signal_C2V_1p0_C3_1p0'][0]:.5f}, bkg MC {bkg[r][0]:.3f}, data {'blind' if r == 'A' and not args.unblind_a else f'{dat[r][0]:.0f}'}")
    for name in SIGNALS:
        up, nom = out.get(f"{run_tag}/A/{name}__{PDF_NAME}Up"), out[f"{run_tag}/A/{name}"]
        if up is not None: print(f"  {name}: PDF kappa in A = {up[0] / nom[0]:.4f}")
    print(f"  data-driven closure: delta = {closure['delta']:.6g} (scheme {closure['scheme']})")
    print(f"Check the inputs with: python -m vbsvvh_stat validate {args.out_dir}/channel.yaml")
    print(f"vbsvvh-stat config: vbsvvh-stat run {args.out_dir}/result.yaml")


if __name__ == "__main__":
    main()
