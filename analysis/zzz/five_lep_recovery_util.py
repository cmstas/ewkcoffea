import awkward as ak

def to_vec(obj, with_name="PtEtaPhiMCollection"):
    """Same function as analysis_processor.py:31, repeated so this runs standalone."""
    return ak.zip({
        "pt": obj.pt,
        "eta": obj.eta,
        "phi": obj.phi,
        "mass": obj.mass,
    }, with_name=with_name)


def to_vec_massless(obj, with_name="PtEtaPhiMCollection"):
    """to_vec for a collection with no mass, i.e. IsoTrack.

    Photon and TrigObj get a zero mass synthesised by NanoAODSchema even though
    no *_mass branch is in the file, so to_vec works on them.  IsoTrack gets
    nothing and to_vec raises on obj.mass.  The assumed mass moves the pair mass
    by <1e-3 GeV against a 20 GeV window, so 0 is fine.
    """
    return ak.zip({
        "pt": obj.pt,
        "eta": obj.eta,
        "phi": obj.phi,
        "mass": ak.zeros_like(obj.pt),
    }, with_name=with_name)


def min_dr_to(obj, leps):
    """Smallest dR between each object and any of the selected leptons.

    Takes the raw collection: metric_table needs only eta/phi, so it works
    on IsoTrack too, despite IsoTrack having no vector behaviour.
    """
    return ak.min(obj.metric_table(leps), axis=2)


def best_pair_mass(unpaired_vec, cands, mz):
    """Mass of the unpaired lepton plus whichever candidate lands closest to mZ.

    Both arguments must carry the SAME behaviour class or awkward refuses to add
    them; five_lep_categories puts everything through to_vec to guarantee that.
    None where the event has no surviving candidate.
    """
    masses = (cands + unpaired_vec).mass
    best = ak.argmin(abs(masses - mz), axis=1, keepdims=True)
    return ak.firsts(masses[best])


def select_photons(photon, leps):
    """Photons that look like a lost electron: pixel seed required, loose MVA ID.

    The charged iso branch is named differently per era and the two are mutually
    exclusive (checked on nov27_ref: Run 2 has only the plain one, Run 3 only the
    quadratic), so pick it off the collection rather than taking an era flag.
    """
    if "pfRelIso03_chg_quadratic" in photon.fields:
        iso = photon.pfRelIso03_chg_quadratic
    else:
        iso = photon.pfRelIso03_chg
    keep = (
        ak.values_astype(photon.pixelSeed, bool)
        & (photon.mvaID > -0.75)
        & (iso < 0.3)
        & (min_dr_to(photon, leps) > 0.08)
    )
    return to_vec(photon[keep])


def select_trigobjs(trgobj, leps, unpaired_charge):
    """L3 muon trigger objects with the opposite L1 charge to the unpaired muon."""
    keep = (
        (abs(trgobj.id) == 13)
        & (trgobj.l1charge != 0)
        & (trgobj.l1charge * unpaired_charge < 0)
        & (min_dr_to(trgobj, leps) > 0.1)
    )
    return to_vec(trgobj[keep])


def select_isotracks(isotrk, leps, unpaired_charge, unpaired_is_ele):
    """Isolated tracks, with impact parameters tightened for a lost muon.

    No isPFcand cut: lost tracks are ~90% of the collection and are most of
    what this category is for, so requiring a PF candidate would throw the
    signal away.  No pt cut either -- Tab. tab:obj_recovery has neither.
    """
    dxy_max = ak.where(unpaired_is_ele, 0.05, 0.01)
    dz_max = ak.where(unpaired_is_ele, 0.05, 0.03)
    keep = (
        ak.values_astype(isotrk.isHighPurityTrack, bool)
        & (abs(isotrk.dxy) < dxy_max)
        & (abs(isotrk.dz) < dz_max)
        & (isotrk.charge != unpaired_charge)
        & (min_dr_to(isotrk, leps) > 0.3)
    )
    return to_vec_massless(isotrk[keep])


def five_lep_categories(events, leps, unpaired, has_unpaired, mz):
    """Masks and recovered masses for the three 5l categories.

    leps          the five selected leptons
    unpaired      the unpaired lepton, one record per event (option type)
    has_unpaired  True where exactly one lepton is left over
    """
    charge = ak.fill_none(unpaired.charge, 0)
    is_ele = ak.fill_none(abs(unpaired.pdgId) == 11, False)
    is_mu = ak.fill_none(abs(unpaired.pdgId) == 13, False)
    unpaired_vec = to_vec(unpaired)

    photons = select_photons(events.Photon, leps)
    trigobjs = select_trigobjs(events.TrigObj, leps, charge)
    isotracks = select_isotracks(events.IsoTrack, leps, charge, is_ele)

    m_photon = ak.fill_none(best_pair_mass(unpaired_vec, photons, mz), -1)
    m_trigobj = ak.fill_none(best_pair_mass(unpaired_vec, trigobjs, mz), -1)
    m_track = ak.fill_none(best_pair_mass(unpaired_vec, isotracks, mz), -1)

    in_photon = has_unpaired & is_ele & (m_photon > 81) & (m_photon < 101)
    in_trigobj = has_unpaired & is_mu & (m_trigobj > 81) & (m_trigobj < 101)

    # Wider window for a lost electron: its track loses momentum to bremsstrahlung.
    track_lo = ak.where(is_ele, 60.0, 80.0)
    in_track = has_unpaired & (m_track > track_lo) & (m_track < 100)
    # Disjoint by construction: the track category is the catch-all.
    in_track = in_track & ~in_photon & ~in_trigobj

    out = {
        "cat_5l_photon": in_photon,
        "cat_5l_trigobj": in_trigobj,
        "cat_5l_track": in_track,
        "m_5l_photon": m_photon,
        "m_5l_trigobj": m_trigobj,
        "m_5l_track": m_track,
    }
    return out
