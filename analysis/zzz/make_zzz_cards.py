#!/usr/bin/env python
"""Make one combine datacard per ZZZ signal region, for ONE pkl file."""

import argparse
import gzip
import math
import os
import pickle
import sys

# check_zzz_hists.py is __main__-guarded, so importing it runs nothing.
ZZZ_DIR = "/home/k.mohrman/zzz/ewkcoffea/analysis/zzz"
sys.path.insert(0, ZZZ_DIR)
import check_zzz_hists as czh


# ============================== CONFIG ======================================

# Region name -> coffea category name.  One card is written per entry.
# Ordered by lepton multiplicity: 6l, then the 5l recovery categories, then 4l.
# The 5l ones need a pkl made with the five_lep_recovery wiring; an older pkl
# raises KeyError in region_yields rather than quietly writing fewer cards.
REGIONS = {
    "6l_3z":     "4l_minmll_2z_0bt_6l_3z",
    "6l_2z":     "4l_minmll_2z_0bt_6l_2z_mh150l",
    "6l_other":  "6l_other_mll_0bt",
    "5l_photon": "4l_minmll_2z_0bt_5lx_photon",
    "5l_trgobj": "4l_minmll_2z_0bt_5lx_trgobj",
    "5l_isotrk": "4l_minmll_2z_0bt_5lx_isotrk",
    "4lmet_b1":  "4l_minmll_2z_4lx_0bm_met40_NNbin1",
    "4lmet_b2":  "4l_minmll_2z_4lx_0bm_met40_NNbin2",
    "4lmet_b3":  "4l_minmll_2z_4lx_0bm_met40_NNbin3",
    "4lmet_b4":  "4l_minmll_2z_4lx_0bm_met40_NNbin4",
    "4lbb_b1":   "4l_minmll_2z_4lx_2j_2blm_NNbin1",
    "4lbb_b2":   "4l_minmll_2z_4lx_2j_2blm_NNbin2",
    "4lbb_b3":   "4l_minmll_2z_4lx_2j_2blm_NNbin3",
}

# Card process -> which check_zzz_hists groups it is built from.
# Signals first: they get ids 0, -1, ...; backgrounds get 1, 2, ...
# Every group in the grouping dict must appear exactly once across these two
# maps -- check_process_map() enforces it.
SIG_PROCS = {
    "ZZZ": ["ZZZ"],
    "ZH":  ["ZH"],
}
BKG_PROCS = {
    "ZZ":       ["ZZ"],
    "triboson": ["WWZ", "WZZ"],
    "other":    ["DY", "ttbar", "ttH", "tXZ", "WZ", "other"],
}

BKG_LNN    = 1.30     # normalisation uncertainty on each background process
ADD_MCSTAT = True     # one lnN per process per bin from the MC-stat error on its yield
RATE_FLOOR = 1e-6     # combine rejects rates <= 0; floor them here instead
VAR        = "njets"  # any fully-filled variable -- the yield is its integral

# combineCards.py correlates nuisances that share a NAME.  With True the
# nuisance is called e.g. "r2_sr_6l_3z_ZZ_norm", so each region in each era
# floats independently.  Set False to call it "ZZ_norm" everywhere, which makes
# that background fully correlated across every card you combine.
NUISANCE_PER_BIN = True

# get_yields_per_cat adds these itself; they are summary rows, not physics groups.
IGNORED_GROUPS = {"Signal", "Background", "Data"}

# ============================================================================


def all_card_processes():
    """Card process -> list of groups, signals first then backgrounds."""
    procs = {}
    for name in SIG_PROCS:
        procs[name] = SIG_PROCS[name]
    for name in BKG_PROCS:
        procs[name] = BKG_PROCS[name]
    return procs


def process_order():
    """The order processes appear in every card: signals first."""
    order = []
    for name in SIG_PROCS:
        order.append(name)
    for name in BKG_PROCS:
        order.append(name)
    return order


def check_process_map(grp_dict, grp_name):
    """Refuse to run if this script and check_zzz_hists disagree about groups."""
    assigned = []
    for groups in all_card_processes().values():
        for group in groups:
            assigned.append(group)

    problems = []

    dupes = set()
    for group in assigned:
        if assigned.count(group) > 1:
            dupes.add(group)
    if dupes:
        problems.append(f"assigned to more than one card process: {sorted(dupes)}")

    unassigned = set()
    for group in grp_dict:
        if group not in IGNORED_GROUPS and group not in assigned:
            unassigned.add(group)
    if unassigned:
        problems.append(f"in {grp_name} but not assigned to any card process: {sorted(unassigned)}")

    stale = set()
    for group in assigned:
        if group not in grp_dict:
            stale.add(group)
    if stale:
        problems.append(f"named in SIG_PROCS/BKG_PROCS but absent from {grp_name}: {sorted(stale)}")

    if problems:
        raise ValueError("group mismatch -- fix SIG_PROCS/BKG_PROCS:\n  " + "\n  ".join(problems))


def region_yields(pkl_path, grp_name, lumi_scale):
    """{region name: {card process: yield}} for one pkl, plus what got floored."""
    with gzip.open(pkl_path, "rb") as f:
        histo = pickle.load(f)
    grp = getattr(czh, grp_name)
    check_process_map(grp, grp_name)

    categories = []
    for cat in REGIONS.values():
        categories.append(cat)

    # lepflav_bin="all" sums the lepton-flavour axis.  Leave it out and
    # get_yields_per_cat returns an ARRAY per group (one per flavour) instead of
    # a number -- which is also where its "invalid value in divide" warnings
    # come from.  We want the flavour-inclusive yield.
    ylds = czh.get_yields_per_cat(histo, VAR, grp, None, categories, lepflav_bin="all")

    procs = all_card_processes()
    out = {}
    for region, cat in REGIONS.items():
        if cat not in ylds:
            raise KeyError(f"category {cat!r} not found in {pkl_path}")
        out[region] = {}
        for proc, groups in procs.items():
            total = 0.0
            var = 0.0
            for group in groups:
                total += float(ylds[cat][group][0])
                err = float(ylds[cat][group][1])
                var += err * err
            # get_yields_per_cat returns [yield, sqrt(variance)] per group.  The
            # groups are disjoint sets of samples, so their errors add in
            # quadrature.  Scaling multiplies yield and error alike, which leaves
            # the RELATIVE MC-stat uncertainty unchanged.
            out[region][proc] = (total * lumi_scale, math.sqrt(var) * lumi_scale)

    # A floored rate keeps no MC-stat error: err/rate against 1e-6 is meaningless,
    # and an error of 0 is what tells write_card to skip the nuisance.
    floored = []
    for region in out:
        for proc in out[region]:
            val, err = out[region][proc]
            if val <= 0:
                floored.append((region, proc, val))
                out[region][proc] = (RATE_FLOOR, 0.0)
    return out, floored


def write_card(path, bin_name, ylds, note=""):
    """Write the datacard for ONE region.  ylds is {process: (yield, mc-stat error)}."""
    order = process_order()

    # combine convention: signals get ids <= 0, backgrounds get ids >= 1.
    pid = {}
    next_sig = 0
    next_bkg = 1
    for proc in order:
        if proc in SIG_PROCS:
            pid[proc] = next_sig
            next_sig -= 1
        else:
            pid[proc] = next_bkg
            next_bkg += 1

    # observation is the background-only expectation: these are expected
    # (blind) limits, so the "data" is the b-only Asimov, NOT S+B.
    obs = 0.0
    for proc in BKG_PROCS:
        obs += ylds[proc][0]

    def row(label, items):
        text = label
        for item in items:
            text += f"  {item}"
        return text + "\n"

    with open(path, "w") as f:
        if note:
            f.write(f"# {note}\n")
        f.write(f"# region {bin_name}\n")
        f.write("# observation = background-only expectation (expected/blind limits)\n")
        f.write("imax 1  number of channels\n")
        # jmax is ALL processes minus one, not the background count: combine's
        # parser checks jmax+1 == number of processes, which assumes a single
        # signal.  With two signals (ZZZ and ZH) jmax = len(BKG_PROCS) makes it
        # raise "Found 5 processes ... declared jmax = 4".
        f.write(f"jmax {len(SIG_PROCS) + len(BKG_PROCS) - 1}  number of processes minus one\n")
        f.write("kmax *  number of nuisance parameters\n")
        f.write("-" * 60 + "\n")
        f.write(row("bin", [bin_name]))
        f.write(row("observation", [obs]))
        f.write("-" * 60 + "\n")

        bin_cells = []
        proc_cells = []
        pid_cells = []
        rate_cells = []
        for proc in order:
            bin_cells.append(bin_name)
            proc_cells.append(proc)
            pid_cells.append(pid[proc])
            rate_cells.append(ylds[proc][0])
        f.write(row("bin", bin_cells))
        f.write(row("process", proc_cells))
        f.write(row("process", pid_cells))
        f.write(row("rate", rate_cells))
        f.write("-" * 60 + "\n")

        for bkg in BKG_PROCS:
            if NUISANCE_PER_BIN:
                nuis = f"{bin_name}_{bkg}_norm"
            else:
                nuis = f"{bkg}_norm"
            cells = []
            for proc in order:
                if proc == bkg:
                    cells.append(BKG_LNN)
                else:
                    cells.append("-")
            f.write(row(f"{nuis} lnN", cells))

        # MC-stat: one lnN per process per bin, kappa = 1 + err/rate.  These are
        # uncorrelated between processes and between bins, which is right for
        # disjoint samples and disjoint event sets.  Skipped where the error is 0
        # (a floored rate) -- that is the only case, since a real process with a
        # nonzero yield always has a nonzero variance.
        if ADD_MCSTAT:
            for proc in order:
                val, err = ylds[proc]
                if err <= 0:
                    continue
                cells = []
                for other in order:
                    if other == proc:
                        cells.append(1.0 + err / val)
                    else:
                        cells.append("-")
                f.write(row(f"{bin_name}_{proc}_mcstat lnN", cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pkl_file_path", help="The path to the pkl file")
    ap.add_argument("-r", "--run", default="r2", choices=["r2", "r3"], help="Which run (picks the grouping dict)")
    ap.add_argument("-t", "--tag", default=None, help="Prefix for bin and nuisance names (default: the -r value)")
    ap.add_argument("-l", "--lumi-scale", type=float, default=1.0, help="Multiply all yields by this (default 1, i.e. as simulated)")
    ap.add_argument("-o", "--output-name", default=None, help="Output dir (default: cards)")
    args = ap.parse_args()

    if args.run == "r2":
        grp_name = "GRP_DICT_FULL_R2"
    else:
        grp_name = "GRP_DICT_FULL_R3"

    tag = args.tag
    if tag is None:
        tag = args.run

    outdir = args.output_name
    if outdir is None:
        outdir = "cards"
    os.makedirs(outdir, exist_ok=True)

    ylds, floored = region_yields(args.pkl_file_path, grp_name, args.lumi_scale)
    note = f"ZZZ {tag}, from {args.pkl_file_path} x{args.lumi_scale}"

    # Not a yield dump: this reports values the script CHANGED on the way out.
    if floored:
        print(f"floored to {RATE_FLOOR:g} (was <= 0):")
        for region, proc, val in floored:
            print(f"   {region:<18} {proc:<10} {val:>12.5g}")

    for region in REGIONS:
        bin_name = f"{tag}_{region}"
        path = os.path.join(outdir, f"dc_{bin_name}.txt")
        write_card(path, bin_name, ylds[region], note)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
