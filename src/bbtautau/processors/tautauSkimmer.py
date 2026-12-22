"""
Skimmer for bbtautau analysis.
Based on https://github.com/LPC-HH/HH4b/blob/main/src/HH4b/processors/bbbbSkimmer.py.

Author(s): Raghav Kansal, C. Ramon
"""

from __future__ import annotations

import logging
import pathlib
import time
from collections import OrderedDict

import awkward as ak
import numpy as np
from boostedhh import hh_vars
from boostedhh.processors import SkimmerABC, utils
from boostedhh.processors.corrections import (
    JECs,
    add_pileup_weight_update,
    add_ps_weight,
    get_electron_scale_smearing,
    get_jetveto_event,
    get_muon_scale_smearing,
    get_pdf_weights,
    get_scale_weights,
    get_tau_tes,
)
from boostedhh.processors.utils import (
    P4,
    PAD_VAL,
    PDGID,
    add_selection,
    pad_val,
)
from coffea import processor
from coffea.analysis_tools import PackedSelection, Weights

from bbtautau.HLTs import HLTs
from .muon_corrections import correct_muons
from . import GenSelection, objects

# mapping samples to the appropriate function for doing gen-level selections
gen_selection_dict = {
    #"HHto4B": GenSelection.gen_selection_HH4b,
    #"HHto2B2Tau": GenSelection.gen_selection_HHbbtautau,
    "DYto2Tau": GenSelection.gen_selection_Ztautau,
    "DYto2L": GenSelection.gen_selection_Zll,  # inclusive dilepton (2022/2023)
    "DYto2E": GenSelection.gen_selection_Zll,  # split ee/mumu naming (2024)
    "DYto2Mu": GenSelection.gen_selection_Zll,
    # single-Higgs H->tautau production modes
    "To2TauUncorrelatedDecay": GenSelection.gen_selection_Htautau,
    "to2TauUncorrelatedDecay": GenSelection.gen_selection_Htautau,
    "ttHtoNoB": GenSelection.gen_selection_Htautau,
    "WtoLNu": GenSelection.gen_selection_inclusive_taus,
    "TTto2L2Nu": GenSelection.gen_selection_inclusive_taus,
    "TTto4Q": GenSelection.gen_selection_inclusive_taus,
    "TTtoLNu2Q": GenSelection.gen_selection_inclusive_taus,
}

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

package_path = str(pathlib.Path(__file__).parent.parent.resolve())


class tautauSkimmer(SkimmerABC):
    """
    Skims nanoaod files, saving selected branches and events passing preselection cuts
    (and triggers for data).
    """

    # name in nano files: name in the skimmed output
    skim_vars = {  # noqa: RUF012
        "Jet": {
            **P4,
            "rawFactor": "rawFactor",
            "btagPNetB": "btagPNetB",
        },
        "MET": {
            "pt": "Pt",
            "phi": "Phi",
        },
        # electrons and muons, saved only in the ehad / mhad channels
        "Lepton": {
            **P4,
            "charge": "charge",
            "miniPFRelIso_all": "miniIso",
        },
        "Tau": {
            **P4,
            "charge": "charge",
            "idDeepTau2018v2p5VSjet": "DeepTauvsJet",
            "idDeepTau2018v2p5VSmu": "DeepTauvsMu",
            "idDeepTau2018v2p5VSe": "DeepTauvsE",
        },
        "BoostedTau": {
            **P4,
            "charge": "charge",
            "idMVAnewDM2017v2": "idMVAnewDM2017v2",
        },
        "SubJet": {
            **P4,
        },
        "FatJet": {
            **P4,
            "msoftdrop": "Msd",
            "t32": "Tau3OverTau2",
            "rawFactor": "rawFactor",
            "particleNet_massCorr": "particleNet_massCorr",
            # tagger variables added below
        },
        #"GenHiggs": P4,
        "Event": {
            "run": "run",
            "event": "event",
            "luminosityBlock": "luminosityBlock",
        },
        "Pileup": {
            "nPU",
        },
        "TriggerObject": {
            "pt": "Pt",
            "eta": "Eta",
            "phi": "Phi",
            "filterBits": "Bit",
        },
    }

    # only these branches are written to the output
    save_vars = [
        # event info
        "run",
        "event",
        "luminosityBlock",
        "nPU",
        "nPV",
        "ht",
        "nFatJets",
        "nTaus",
        "nElectrons",
        "nMuons",
        # MET
        "METPt",
        "METPhi",
        # AK8 jets
        "ak8FatJetPt",
        "ak8FatJetEta",
        "ak8FatJetPhi",
        "ak8FatJetMass",
        "ak8FatJetMsd",
        "ak8FatJetMatchedGenJetPt",
        "ak8FatJetParTXtauhtauhvsQCDTop",
        "ak8FatJetParTXtauhtauhvsQCD",
        "ak8FatJetParTXbbvsQCD",
        "ak8FatJetParTmassResApplied",
        "ak8FatJetParTmassVisApplied",
        "ak8FatJetCAmsoftdrop",
        "ak8FatJetSubleadingMETdPhi",
        # taus
        "TauPt",
        "TauEta",
        "TauPhi",
        "Taucharge",
        "TauDeepTauvsJet",
        "TauDeepTauvsMu",
        "TauDeepTauvsE",
    ]
    # plus every branch starting with these (triggers, weights and variations, gen info)
    save_prefixes = ("HLT_", "weight", "Gen")

    # hadhad: 0 leptons; ehad / mhad: exactly one electron / muon inside an AK8 jet
    channels = ("hadhad", "ehad", "mhad")

    # dR(lepton, AK8 jet) for the lepton to count as inside the jet (ehad / mhad)
    lepton_fatjet_dr = 0.8

    # only applied if fatjet_bb_preselection is True
    preselection = {  # noqa: RUF012
        # roughly, 85% signal efficiency, 2% QCD efficiency (pT: 250-400, mSD:0-250, mRegLegacy:40-250)
        "pnet-legacy": 0.8,
        "pnet-v12": 0.3,
        "glopart-v2": 0.3,
    }

    fatjet_selection = {  # noqa: RUF012
        "object_pt": 170,
        "pt": 230,
        "eta": 2.5,
        "msd": 50,
        "mreg": 0,
    }

    #vbf_jet_selection = {  # noqa: RUF012
    #    "pt": 25,
    #    "eta_max": 4.7,
    #    "id": "tight",
    #    "dr_fatjets": 1.2,
    #    "dr_leptons": 0.4,
    #}

    ak4_bjet_selection = {  # noqa: RUF012
        "pt": 25,
        "eta_max": 2.5,
        "id": "tight",
        "dr_fatjets": 0.9,
        "dr_leptons": 0.4,
    }

    ak4_bjet_lepton_selection = {  # noqa: RUF012
        "electron_pt": 5,
        "muon_pt": 7,
    }

    def __init__(
        self,
        xsecs: dict = None,
        save_systematics: bool = False,
        region: str = "signal",
        nano_version: str = "v12_private",
        fatjet_pt_cut: float = None,
        fatjet_bb_preselection: bool = False,
        prescale_factor: int = None,
        channel: str = "hadhad",
    ):
        super().__init__()

        # fail here, before any jobs run, rather than skimming with no lepton cut
        if channel not in self.channels:
            raise ValueError(f"Invalid channel {channel!r}, choose from {self.channels}")
        self._channel = channel

        self.XSECS = xsecs if xsecs is not None else {}  # in pb
        # HLT selection
        self.HLTs = {"signal": HLTs.hlt_list(hlt_prefix=False)}
        self.HLTs = self.HLTs[region]
        self._systematics = save_systematics
        self._nano_version = nano_version
        self._region = region
        self._accumulator = processor.dict_accumulator({})
        self._fatjet_bb_preselection = fatjet_bb_preselection
        self._prescale_factor = prescale_factor
        # JMSR
        self.jmsr_vars = ["msoftdrop", "particleNet_mass_legacy", "ParTmassVis", "ParTmassRes"]
        # particlenet NOT legacy variables
        pnet_vars = [
            "XbbVsQCD",
            "XteVsQCD",
            "XtmVsQCD",
            "XttVsQCD",
        ]
        self.skim_vars["FatJet"] = {
            **self.skim_vars["FatJet"],
            **{f"particleNet_{var}": f"PNet{var}" for var in pnet_vars},
        }

        # 2022+2023, v12, more QCD/Top/ParTs var
        if nano_version.startswith("v12"):

            pnet_vars_legacy = [
                "Xbb",
                "QCD",
                "QCDb",
                "QCDbb",
                "QCDcc",
                "QCDc",
                "QCDothers",
                "XbbvsQCD",
                "mass",
            ]
            self.skim_vars["FatJet"] = {
                **self.skim_vars["FatJet"],
                **{f"particleNetLegacy_{var}": f"PNet{var}Legacy" for var in pnet_vars_legacy},
            }

            # glopart variables
            glopart_vars = [
                "QCD1HF",
                "QCD2HF",
                "QCD0HF",
                "TopW",
                "TopbW",
                "TopbWev",
                "TopbWmv",
                "TopbWtauhv",
                "TopbWq",
                "TopbWqq",
                "Xbb",
                "Xcc",
                "Xcs",
                "Xgg",
                "Xqq",
                "Xtauhtaue",
                "Xtauhtauh",
                "Xtauhtaum",
                # Derived variables
                "massResCorr",
                "massVisCorr",
                "massResApplied",
                "massVisApplied",
                "QCD",
                "Top",
                "XbbvsQCD",
                "XbbvsQCDTop",
                "XtauhtauevsQCD",
                "XtauhtauevsQCDTop",
                "XtauhtaumvsQCD",
                "XtauhtaumvsQCDTop",
                "XtauhtauhvsQCD",
                "XtauhtauhvsQCDTop",
                "XtauhtauevsQCDOtherTau",
                "XtauhtauevsQCDTopOtherTau",
                "XtauhtaumvsQCDOtherTau",
                "XtauhtaumvsQCDTopOtherTau",
                "XtauhtauhvsQCDOtherTau",
                "XtauhtauhvsQCDTopOtherTau",
                "XtauhtauevsTopOtherTau",
                "XtauhtaumvsTopOtherTau",
                "XtauhtauhvsTopOtherTau",
            ]

            self.skim_vars["FatJet"] = {
                **self.skim_vars["FatJet"],
                **{f"globalParT_{var}": f"ParT{var}" for var in glopart_vars},
            }

        elif nano_version.startswith("v15"):

            pnet_vars_legacy = [
                "Xbb",
                "QCD",
                "XbbvsQCD",
                "mass",
            ]
            self.skim_vars["FatJet"] = {
                **self.skim_vars["FatJet"],
                **{f"particleNetLegacy_{var}": f"PNet{var}Legacy" for var in pnet_vars_legacy},
            }

            # glopart variables
            glopart_vars = [
                "TopbWev",
                "TopbWmv",
                "TopbWq",
                "TopbWqq",
                "TopbWtauhv",
                "Xbb",
                "Xcc",
                "Xcs",
                "Xqq",
                "Xtauhtaue",
                "Xtauhtauh",
                "Xtauhtaum",
                # Derived variables
                "massResCorr",
                "massVisCorr",
                "massResApplied",
                "massVisApplied",
                "QCD",
                "Top",
                "XbbvsQCD",
                "XbbvsQCDTop",
                "XtauhtauevsQCD",
                "XtauhtauevsQCDTop",
                "XtauhtaumvsQCD",
                "XtauhtaumvsQCDTop",
                "XtauhtauhvsQCD",
                "XtauhtauhvsQCDTop",
            ]

            self.skim_vars["FatJet"] = {
                **self.skim_vars["FatJet"],
                **{f"globalParT_{var}": f"ParT{var}" for var in glopart_vars},
            }

        # CA variables
        ca_vars = [
            "tau_number",
            "tau_number_in_fatjet",
            "globalParT_massVisApplied_oneHPSTau",
            "globalParT_massVisApplied_oneHPSTau_thth",
            "globalParT_massVisApplied_oneHPSTauorMuon_thtm",
            "globalParT_massVisApplied_oneHPSTauorElectron_thte",
            "globalParT_massVisApplied_with_delta_axis_merged",
            "globalParT_massVisApplied_oneHPSTauorLepton_flag",
            "globalParT_massVisApplied_000_fatjetwithMET",
            "globalParT_massVisApplied_000_fatjet",
            "globalParT_massVisApplied_000_fatjet_MET_with_same_dirc",
            "mass_merged",
            "msoftdrop_merged",
            "globalParT_massVisApplied_merged",
            "globalParT_massResApplied_merged",
            "particleNet_mass_legacy_merged",
            "Tauflag",
            "one_elec_in_fatjet",
            "one_muon_in_fatjet",
            "one_elec",
            "one_muon",
            "mass_fatjet_et",
            "mass_fatjet_mt",
            "isDauTau",
            "mass",
            "msoftdrop",
            "globalParT_massVisApplied",
            "globalParT_massResApplied",
            "particleNet_mass_legacy",
            "dau0_pt",
            "dau1_pt",
            "dau0_eta",
            "dau1_eta",
            "dau0_phi",
            "dau1_phi",
            "dau0_mass",
            "dau1_mass",
            "ntaus_perfatjets",
            "mass_subjets",
            "mass_boostedtaus",
            "nsubjets_perfatjets",
            "mass_fatjets",
            "mass_mt",
            "msoftdrop_mt",
            "globalParT_massVisApplied_mt",
            "globalParT_massResApplied_mt",
            "particleNet_mass_legacy_mt",
            "isDauTau_mt",
            "dau0_pt_mt",
            "dau1_pt_mt",
            "dau0_eta_mt",
            "dau1_eta_mt",
            "dau0_phi_mt",
            "dau1_phi_mt",
            "dau0_mass_mt",
            "dau1_mass_mt",
            "ntaus_perfatjets_mt",
            "mass_subjets_mt",
            "mass_boostedtaus_mt",
            "nsubjets_perfatjets_mt",
            "mass_subjets_mt_01",
            "muon_subjet_dr02",
            "mass_subjets_mt_1",
            "mass_subjets_mt_0",
            "mass_et",
            "msoftdrop_et",
            "globalParT_massVisApplied_et",
            "globalParT_massResApplied_et",
            "particleNet_mass_legacy_et",
            "isDauTau_et",
            "dau0_pt_et",
            "dau1_pt_et",
            "dau0_eta_et",
            "dau1_eta_et",
            "dau0_phi_et",
            "dau1_phi_et",
            "dau0_mass_et",
            "dau1_mass_et",
            "ntaus_perfatjets_et",
            "mass_subjets_et",
            "mass_boostedtaus_et",
            "nsubjets_perfatjets_et",
            "mass_subjets_et_01",
            "elec_subjet_dr02",
            "mass_subjets_et_1",
            "mass_subjets_et_0",
        ]

        self.skim_vars["FatJet"] = {
            **self.skim_vars["FatJet"],
            **{f"CA_{var}": f"CA{var}" for var in ca_vars},
        }

        # per-instance copies so the class-level lists stay untouched
        self.save_vars = list(self.save_vars)
        self.save_vars += [f"ak8FatJetPt_{s}_{d}" for s in ("JES", "JER") for d in ("up", "down")]
        self.save_prefixes = tuple(self.save_prefixes)
        if self._channel in ("ehad", "mhad"):
            lep = "Electron" if self._channel == "ehad" else "Muon"
            tag, word = ("et", "elec") if self._channel == "ehad" else ("mt", "muon")
            self.save_vars += [
                f"{lname}{key}"
                for lname in ("Electron", "Muon")
                for key in self.skim_vars["Lepton"].values()
            ]
            # tagger scores for this channel
            tautau = "tauhtaue" if self._channel == "ehad" else "tauhtaum"
            self.save_vars += [f"ak8FatJetParTX{tautau}vs{bkg}" for bkg in ("QCD", "QCDTop")]
            # dR between each AK8 jet and the closest selected-flavour lepton
            self.save_vars.append("ak8FatJetLepdR")
            self.save_vars += [f"{lep}Pt_{s}_{d}" for s in ("Scale", "Res") for d in ("up", "down")]
            # CA masses / flags for this channel, e.g. CAmass_et, CAone_elec_in_fatjet
            self.save_vars += [
                f"ak8FatJetCA{var}"
                for var in ca_vars
                if var.endswith(f"_{tag}") or f"_{tag}_" in var or word in var
            ]
            # lepton trigger-matching flags (e.g. ElectronTrigMatchEGamma)
            self.save_prefixes += (f"{lep}TrigMatch",)

        # update fatjet pT cut
        if fatjet_pt_cut is not None:
            self.fatjet_selection["pt"] = fatjet_pt_cut

        logger.info(
            f"Running skimmer with:\nchannel {self._channel}\nsystematics {self._systematics}\nregion {self._region}\nfatjet pt cut {self.fatjet_selection['pt']}"
        )

    
    @property
    def accumulator(self):
        return self._accumulator

    def process(self, events: ak.Array):
        """Runs event processor for different types of jets"""

        start = time.time()
        logging.info(f"# events {len(events)}")

        year = events.metadata["dataset"].split("_")[0]
        dataset = "_".join(events.metadata["dataset"].split("_")[1:])
        isData = not hasattr(events, "genWeight")

        # datasets for saving jec variations
        isJECs = (  # noqa: F841
            "HHto4B" in dataset
            or "TT" in dataset
            or "Wto2Q" in dataset
            or "Zto2Q" in dataset
            or "Hto2B" in dataset
            or "WW" in dataset
            or "ZZ" in dataset
            or "WZ" in dataset
        )

        # gen-weights
        gen_weights = events["genWeight"].to_numpy() if not isData else None
        n_events = len(events) if isData else np.sum(gen_weights)

        # selection and cutflow
        selection = PackedSelection()
        cutflow = OrderedDict()
        cutflow["all"] = n_events
        selection_args = (selection, cutflow, isData, gen_weights)

        # JEC factory loader
        JEC_loader = JECs(year)

        #########################
        # Object definitions
        #########################

        print("starting object selection", f"{time.time() - start:.2f}")

        # Leptons
        num_leptons = 2
        # Select on scale/smearing/TES-corrected leptons
        electrons_corr, ele_shifts = get_electron_scale_smearing(events, events.Electron, year, isData)
        # keep electron pt variations as fields so they follow the object selection
        if ele_shifts is not None:
            for shift, vals in ele_shifts["pt"].items():
                if shift:
                    electrons_corr[f"pt_{shift.replace('Electron', '')}"] = vals
        muons_corr = correct_muons(events.Muon, events, year, isData)
        muons_corr["pt_raw"] = muons_corr.pt
        muons_corr["pt"] = muons_corr.ptcorr
        taus_corr, _ = get_tau_tes(events.Tau, year, isData=isData)
        veto_electrons, veto_etrigvars = objects.loose_electrons(events, electrons_corr, year)
        veto_muons, veto_mtrigvars = objects.loose_muons(events, muons_corr, year)
        electrons, etrigvars = objects.good_electrons(events, electrons_corr, year)
        muons, mtrigvars = objects.good_muons(events, muons_corr, year)
        taus, ttrigvars = objects.good_taus(events, taus_corr, year)
        boostedtaus = objects.good_boostedtaus(events, events.boostedTau)
        
        # SubJets
        num_subjets = 3
        subjets = events.SubJet

        # These are bools saying if the lepton is matched to a trigger object or not
        trigMatchVars = {**etrigvars, **mtrigvars, **ttrigvars}
        for key, val in trigMatchVars.items():
            trigMatchVars[key] = pad_val(val, num_leptons, False, axis=1).astype(int)

        print("Leptons", f"{time.time() - start:.2f}")

        # TODO: lepton systematics

        # AK4 Jets
        num_ak4_jets = 4
        jets, jec_shifted_jetvars = JEC_loader.get_jec_jets(
            events,
            events.Jet,
            year,
            isData,
            jecs=None,
            fatjets=False,
            applyData=True,
            dataset=dataset,
            nano_version=self._nano_version,
        )

        # MET: PuppiMET for v15, matching bbtautauSkimmer
        if self._nano_version == "v15":
            met = events.PuppiMET
        elif JEC_loader.met_factory is not None:
            met = JEC_loader.met_factory.build(events.MET, jets, {}) if isData else events.MET
        else:
            met = events.MET

        print("ak4 JECs", f"{time.time() - start:.2f}")

        jets = objects.good_ak4jets(jets, nano_version=self._nano_version)
        ht = ak.sum(jets.pt, axis=1)
        print("ak4", f"{time.time() - start:.2f}")

        # AK8 Jets
        num_ak8_jets = 3
        fatjets = objects.get_ak8jets(events.FatJet, nano_version=self._nano_version)  # this adds all our extra variables e.g. TXbb
        fatjets, jec_shifted_fatjetvars = JEC_loader.get_jec_jets(
            events,
            fatjets,
            year,
            isData,
            jecs=utils.jecs,
            fatjets=True,
            applyData=True,
            dataset=dataset,
            nano_version=self._nano_version,
        )
        # keep JES/JER pt variations as fields so they follow the jet selection
        if jec_shifted_fatjetvars is not None:
            for shift, vals in jec_shifted_fatjetvars["pt"].items():
                if shift:
                    fatjets[f"pt_{shift}"] = vals
        print("ak8 JECs", f"{time.time() - start:.2f}")

        fatjets = objects.good_ak8jets(
            fatjets, **self.fatjet_selection, nano_version=self._nano_version
        )

        # # TODO: VBF objects
        # vbf_jets = objects.vbf_jets(
        #     jets,
        #     fatjets_xbb[:, :2],
        #     events,
        #     **self.vbf_jet_selection,
        #     **self.vbf_veto_lepton_selection,
        # )
        # # AK4 objects away from first two fatjets
        ak4_jets_awayfromak8 = objects.ak4_jets_awayfromak8(
             jets,
             fatjets,
             events,
             **self.ak4_bjet_selection,
             **self.ak4_bjet_lepton_selection,
             sort_by = "btag_all"
         )
        
        # # JMSR
        # # TODO: add variations per variable
        # bb_jmsr_shifted_vars = get_jmsr(
        #     fatjets_xbb,
        #     2,
        #     jmsr_vars=self.jmsr_vars,
        #     jms_values={key: [1.0, 0.9, 1.1] for key in self.jmsr_vars},
        #     jmr_values={key: [1.0, 0.9, 1.1] for key in self.jmsr_vars},
        #     isData=isData,
        # )

        fatjets = objects.get_CA_MASS(fatjets, taus, met, subjets, muons, electrons)
        print("CA mass", f"{time.time() - start:.2f}")

        #########################
        # Save / derive variables
        #########################

        # Gen variables - saving HH and bbbb 4-vector info
        genVars = {}
        for d in gen_selection_dict:
            if d in dataset:
                vars_dict = gen_selection_dict[d](events, fatjets, selection_args)
                genVars = {**genVars, **vars_dict}

        # used for normalization to cross section below
        gen_selected = (
            selection.all(*selection.names)
            if len(selection.names)
            else np.ones(len(events)).astype(bool)
        )
        logging.info(f"Passing gen selection: {np.sum(gen_selected)} / {len(events)}")

        # Lepton variables
        # good electrons / muons (only written out for ehad / mhad, see save_vars)
        electronVars = {
            f"Electron{key}": pad_val(electrons[var], num_leptons, axis=1)
            for (var, key) in self.skim_vars["Lepton"].items()
        }
        muonVars = {
            f"Muon{key}": pad_val(muons[var], num_leptons, axis=1)
            for (var, key) in self.skim_vars["Lepton"].items()
        }
        tauVars = {
            f"Tau{key}": pad_val(taus[var], num_leptons, axis=1)
            for (var, key) in self.skim_vars["Tau"].items()
        }
        boostedtauVars = {
            f"BoostedTau{key}": pad_val(boostedtaus[var], num_leptons, axis=1)
            for (var, key) in self.skim_vars["BoostedTau"].items()
        }
        leptonVars = {**electronVars, **muonVars, **tauVars, **boostedtauVars}

        # lepton-channel collections: the selected flavour and the other one
        if self._channel == "ehad":
            chan_leptons, other_leptons = electrons, muons
            chan_veto, other_veto = veto_electrons, veto_muons
        elif self._channel == "mhad":
            chan_leptons, other_leptons = muons, electrons
            chan_veto, other_veto = veto_muons, veto_electrons

        # gen matching of the selected flavour leptons to the reco leptons, for all MC
        if self._channel in ("ehad", "mhad") and not isData:
            lep, pdgid = ("Electron", PDGID.e) if self._channel == "ehad" else ("Muon", PDGID.mu)
            genVars = {
                **genVars,
                **GenSelection.gen_match_leptons(events, chan_leptons, lep, pdgid, num_leptons),
            }

        #Subjets
        subjetVars = {
            f"SubJet{key}": pad_val(subjets[var], num_subjets, axis=1)
            for (var, key) in self.skim_vars["SubJet"].items()
        }

        # AK4 Jet variables
        jet_skimvars = self.skim_vars["Jet"]
        if not isData:
            jet_skimvars = {
                **jet_skimvars,
                "pt_gen": "MatchedGenJetPt",
            }

        ak4JetVars = {
            f"ak4Jet{key}": pad_val(jets[var], num_ak4_jets, axis=1)
            for (var, key) in jet_skimvars.items()
        }

        # if len(ak4_jets_awayfromak8) == 2:
        #     ak4JetAwayVars = {
        #         f"AK4JetAway{key}": pad_val(
        #             ak.concatenate(
        #                 [ak4_jets_awayfromak8[0][var], ak4_jets_awayfromak8[1][var]], axis=1
        #             ),
        #             2,
        #             axis=1,
        #         )
        #         for (var, key) in jet_skimvars.items()
        #     }
        # else:
        #     ak4JetAwayVars = {
        #         f"AK4JetAway{key}": pad_val(ak4_jets_awayfromak8[var], 2, axis=1)
        #         for (var, key) in jet_skimvars.items()
        #     }

        # AK8 Jet variables
        fatjet_skimvars = self.skim_vars["FatJet"]
        if not isData:
            fatjet_skimvars = {
                **fatjet_skimvars,
                "pt_gen": "MatchedGenJetPt",
            }

        ak8FatJetVars = {
            f"ak8FatJet{key}": pad_val(fatjets[var], num_ak8_jets, axis=1)
            for (var, key) in fatjet_skimvars.items()
        }
        if self._channel in ("ehad", "mhad"):
            # dR from each AK8 jet to the closest selected-flavour lepton (PAD_VAL if none)
            ak8FatJetVars["ak8FatJetLepdR"] = pad_val(
                objects.fatjet_lepton_dr(fatjets, chan_leptons), num_ak8_jets, axis=1
            )
        # JES/JER pt variations of the saved AK8 jets (MC only)
        for shift in ("JES_up", "JES_down", "JER_up", "JER_down"):
            if f"pt_{shift}" in fatjets.fields:
                ak8FatJetVars[f"ak8FatJetPt_{shift}"] = pad_val(fatjets[f"pt_{shift}"], num_ak8_jets, axis=1)

        # pt scale/resolution variations of the channel lepton (MC only)
        if self._channel in ("ehad", "mhad") and not isData:
            if self._channel == "ehad":
                lep_shifts = {"Scale_up": "pt_Scale_up", "Scale_down": "pt_Scale_down", "Res_up": "pt_Smear_up", "Res_down": "pt_Smear_down"}
            else:
                lep_shifts = {"Scale_up": "ptscalecorr_up", "Scale_down": "ptscalecorr_down", "Res_up": "ptcorr_resol_up", "Res_down": "ptcorr_resol_down"}
            for shift, field in lep_shifts.items():
                if field in chan_leptons.fields:
                    leptonVars[f"{lep}Pt_{shift}"] = pad_val(chan_leptons[field], num_leptons, axis=1)
        print("Jet vars", f"{time.time() - start:.2f}")

        # # JEC and JMSR
        # if self._region == "signal" and isJECs:
        #     # Jet JEC variables
        #     for var in ["pt"]:
        #         key = self.skim_vars["Jet"][var]
        #         for shift, vals in jec_shifted_jetvars[var].items():
        #             if shift != "":
        #                 ak4JetVars[f"ak4Jet{key}_{shift}"] = pad_val(vals, num_ak4_jets, axis=1)

        #     # FatJet JEC variables
        #     for var in ["pt"]:
        #         key = self.skim_vars["FatJet"][var]
        #         for shift, vals in jec_shifted_bbfatjetvars[var].items():
        #             if shift != "":
        #                 bbFatJetVars[f"bbFatJet{key}_{shift}"] = pad_val(vals, 2, axis=1)

        #     # FatJet JMSR
        #     for var in self.jmsr_vars:
        #         key = fatjet_skimvars[var]
        #         bbFatJetVars[f"bbFatJet{key}_raw"] = bbFatJetVars[f"bbFatJet{key}"]
        #         for shift, vals in bb_jmsr_shifted_vars[var].items():
        #             # overwrite saved mass vars with corrected ones
        #             label = "" if shift == "" else "_" + shift
        #             bbFatJetVars[f"bbFatJet{key}{label}"] = vals

        # MET
        metVars = {f"MET{key}": met[var].to_numpy() for (var, key) in self.skim_vars["MET"].items()}

        # Event variables
        eventVars = {
            key: events[val].to_numpy()
            for key, val in self.skim_vars["Event"].items()
            if key in events.fields
        }
        eventVars["ht"] = ht.to_numpy()
        eventVars["nElectrons"] = ak.num(electrons).to_numpy()
        eventVars["nMuons"] = ak.num(muons).to_numpy()
        eventVars["nTaus"] = ak.num(taus).to_numpy()
        eventVars["nBoostedTaus"] = ak.num(boostedtaus).to_numpy()
        eventVars["nJets"] = ak.num(jets).to_numpy()
        eventVars["nFatJets"] = ak.num(fatjets).to_numpy()
        eventVars["nSubJets"] = ak.num(subjets).to_numpy()
        if isData:
            pileupVars = {key: np.ones(len(events)) * PAD_VAL for key in self.skim_vars["Pileup"]}
        else:
            pileupVars = {key: events.Pileup[key].to_numpy() for key in self.skim_vars["Pileup"]}
        pileupVars = {**pileupVars, "nPV": events.PV["npvs"].to_numpy()}

        # Trigger variables

        HLTVars = {}
        zeros = np.zeros(len(events), dtype="int")
        for trigger in self.HLTs[year]:
            if trigger in events.HLT.fields:
                HLTVars[f"HLT_{trigger}"] = events.HLT[trigger].to_numpy().astype(int)
            else:
                logger.warning(f"Missing {trigger}!")
                HLTVars[f"HLT_{trigger}"] = zeros

        print("HLT vars", f"{time.time() - start:.2f}")

        # # vbfJets
        # vbfJetVars = {
        #     f"VBFJet{key}": pad_val(vbf_jets[var], 2, axis=1)
        #     for (var, key) in self.skim_vars["Jet"].items()
        # }

        # # JEC variations for VBF Jets
        # if self._region == "signal" and isJECs:
        #     for var in ["pt"]:
        #         key = self.skim_vars["Jet"][var]
        #         for label, shift in utils.jecs.items():
        #             if shift in ak.fields(vbf_jets):
        #                 for vari in ["up", "down"]:
        #                     vbfJetVars[f"VBFJet{key}_{label}_{vari}"] = pad_val(
        #                         vbf_jets[shift][vari][var], 2, axis=1
        #                     )



        # Boolean mask: True where btagDeepFlavB > 0.3
        btag_mask = ak4_jets_awayfromak8["btagDeepFlavB"] > 0.3

        # For each event, check if **any** jet satisfies the condition
        ak4JetAwayVars = {
                f"AK4JetAway_nbtag": pad_val(ak.sum(btag_mask, axis = 1),len(ak.sum(btag_mask, axis = 1)),axis=0)
            }

        skimmed_events = {
            **genVars,
            **eventVars,
            **pileupVars,
            **trigMatchVars,
            **HLTVars,
            **ak4JetAwayVars,
            **leptonVars,
            **ak4JetVars,
            **ak8FatJetVars,
            **metVars,
            **subjetVars, 
            # **bbFatJetVars,
            # **trigObjFatJetVars,
            # **vbfJetVars,
        }

        # if self._region == "signal":
        #     bdtVars = self.getBDT(bbFatJetVars, vbfJetVars, ak4JetAwayVars, met_pt, "")
        #     print(bdtVars)
        #     skimmed_events = {
        #         **skimmed_events,
        #         **bdtVars,
        #     }

        print("Vars", f"{time.time() - start:.2f}")

        ######################
        # Selection
        ######################

        HLT_triggered = np.any(
            np.array(
                [events.HLT[trigger] for trigger in self.HLTs[year] if trigger in events.HLT.fields]
            ),
            axis=0,
        )

        # don't apply triggers for now, for trigger studies etc.
        apply_trigger = False
        if apply_trigger:
            add_selection("trigger", HLT_triggered, *selection_args)

        # metfilters
        cut_metfilters = np.ones(len(events), dtype="bool")
        for mf in utils.met_filters:
            if mf in events.Flag.fields:
                cut_metfilters = cut_metfilters & events.Flag[mf]
        add_selection("met_filters", cut_metfilters, *selection_args)

        # jet veto maps
        cut_jetveto = get_jetveto_event(jets, year)
        add_selection("ak4_jetveto", cut_jetveto, *selection_args)

        # # 0b ak4 jets outside fatjet 
        '''
        if len(ak4_jets_awayfromak8) == 2:
            ak4JetAwayVars = {
                f"AK4JetAway_btag": pad_val(
                    ak.concatenate(
                        [ak4_jets_awayfromak8[0]["btagDeepFlavB"], ak4_jets_awayfromak8[1]["btagDeepFlavB"]], axis=1
                    ),
                    2,
                    axis=1,
                )
            }
        else:
            ak4JetAwayVars = {
                f"AK4JetAway_btag": pad_val(ak4_jets_awayfromak8["btagDeepFlavB"], 2, axis=1)
            }
        '''
        # Boolean mask: True where btagDeepFlavB > 0.3

        # For each event, check if **any** jet satisfies the condition
        has_btagged_jet = ak.any(btag_mask, axis=1)
        add_selection("ak4_b_numjets", ~has_btagged_jet, *selection_args)
        


        # >=1 AK8 jets with pT cut (230 GeV by default)
        if self.fatjet_selection["pt"] >= 0:  # if < 0, don't apply any fatjet selection
            cut_pt = (
                np.sum(ak8FatJetVars["ak8FatJetPt"] >= self.fatjet_selection["pt"], axis=1) >= 1
            )
            add_selection("ak8_pt", cut_pt, *selection_args)

        # # >=1 AK8 jets with mSD >= 40 GeV
        # cut_mass = np.sum(ak8FatJetVars["ak8FatJetMsd"] >= 40, axis=1) >= 1
        # add_selection("ak8_mass", cut_mass, *selection_args)

        # |delta phi| between subleading (2nd-highest pT) AK8 jet and MET
        fatjets_padded = ak.pad_none(fatjets, 2, axis=1)
        subleading_fatjet_dphi_met = ak.fill_none(
            fatjets_padded[:, 1].delta_phi(met), PAD_VAL
        ).to_numpy()
        skimmed_events["ak8FatJetSubleadingMETdPhi"] = subleading_fatjet_dphi_met
        cut_subleading_dphi_met = (subleading_fatjet_dphi_met != PAD_VAL) & (
            np.abs(subleading_fatjet_dphi_met) < 0.5
        )
        add_selection("ak8_subleading_met_dphi", cut_subleading_dphi_met, *selection_args)

        # Lepton selection / veto per channel
        if self._channel == "hadhad":
            add_selection(
                "0lep",
                (ak.num(veto_electrons, axis=1) == 0) & (ak.num(veto_muons, axis=1) == 0),
                *selection_args,
            )
        elif self._channel in ("ehad", "mhad"):
            # exactly one good lepton of the channel flavour, none of the other flavour
            cut_1lep = (ak.num(chan_leptons, axis=1) == 1) & (ak.num(other_leptons, axis=1) == 0)
            add_selection("1lep", cut_1lep, *selection_args)

            # the lepton is inside a good AK8 jet (dR < 0.8)
            cut_lep_in_fj = ak.any(
                objects.leptons_in_fatjet(chan_leptons, fatjets, self.lepton_fatjet_dr), axis=1
            )
            add_selection("lep_in_fatjet", cut_lep_in_fj, *selection_args)

            # no extra loose lepton: remove the selected lepton from the veto collection
            # first (good leptons have no isolation, so it may or may not be in there)
            extra_veto = objects.remove_overlap(chan_veto, chan_leptons)
            cut_lep_veto = (ak.num(extra_veto, axis=1) == 0) & (ak.num(other_veto, axis=1) == 0)
            add_selection("extra_lep_veto", cut_lep_veto, *selection_args)
        else:
            # unreachable: the channel is validated in __init__
            raise ValueError(f"Invalid channel {self._channel!r}")
        # if self._region == "signal":
        #     # >=1 bb AK8 jets (ordered by TXbb) with TXbb > 0.8
        #     cut_txbb = (
        #         np.sum(
        #             bbFatJetVars[f"bbFatJet{txbb_str}"] >= self.preselection[self.txbb],
        #             axis=1,
        #         )
        #         >= 1
        #     )
        #     add_selection("ak8bb_txbb0", cut_txbb, *selection_args)

        # VBF veto cut (not now)
        # add_selection("vbf_veto", ~(cut_vbf), *selection_args)
        print("b selection", self._fatjet_bb_preselection)
        if self._fatjet_bb_preselection:
            # at least 1 jet with ParTXbbvsQCD > 0.8
            cut_bb = (
                np.sum(
                    ak8FatJetVars["ak8FatJetParTXbbvsQCD"] >= self.preselection["glopart-v2"],
                    axis=1,
                )
                >= 1
            )
            add_selection("ak8_bb_preselection", cut_bb, *selection_args)
        
        if self._prescale_factor:
            cut_prescale = events.event % self._prescale_factor == 0
            add_selection("prescale", cut_prescale, *selection_args)
        
        print("Selection", f"{time.time() - start:.2f}")

        ######################
        # Weights
        ######################

        totals_dict = {"nevents": n_events}

        if isData:
            skimmed_events["weight"] = np.ones(n_events)
        else:
            weights_dict, totals_temp = self.add_weights(
                events,
                year,
                dataset,
                gen_weights,
                gen_selected,
            )
            skimmed_events = {**skimmed_events, **weights_dict}
            totals_dict = {**totals_dict, **totals_temp}

        ##############################
        # Reshape and apply selections
        ##############################

        sel_all = selection.all(*selection.names)
        skimmed_events = {
            key: value.reshape(len(skimmed_events["weight"]), -1)[sel_all]
            for (key, value) in skimmed_events.items()
            if key in self.save_vars or key.startswith(self.save_prefixes)
        }

        dataframe = self.to_pandas(skimmed_events)
        fname = events.behavior["__events_factory__"]._partition_key.replace("/", "_") + ".parquet"
        self.dump_table(dataframe, fname)

        logger.info(f"Cutflow:\n{cutflow}")

        print("Return ", f"{time.time() - start:.2f}")
        print("Columns:", print(list(dataframe.columns)))
        return {year: {dataset: {"totals": totals_dict, "cutflow": cutflow}}}

    def postprocess(self, accumulator):
        return accumulator

    def add_weights(
        self,
        events,
        year,
        dataset,
        gen_weights,
        gen_selected,
    ) -> tuple[dict, dict]:
        """Adds weights and variations, saves totals for all norm preserving weights and variations"""
        weights = Weights(len(events), storeIndividual=True)
        weights.add("genweight", gen_weights)

        pileup_input = (
            events.Pileup.nPU.to_numpy()
            if "Pu60" in dataset or "Pu70" in dataset
            else events.Pileup.nTrueInt.to_numpy()
        )
        add_pileup_weight_update(weights, year, pileup_input, dataset)
        add_ps_weight(weights, events.PSWeight)

        logger.debug("weights", extra=weights._weights.keys())

        ###################### Save all the weights and variations ######################

        # these weights should not change the overall normalization, so are saved separately
        norm_preserving_weights = hh_vars.norm_preserving_weights

        # dictionary of all weights and variations
        weights_dict = {}
        # dictionary of total # events for norm preserving variations for normalization in postprocessing
        totals_dict = {}

        # nominal
        weights_dict["weight"] = weights.weight()

        # norm preserving weights, used to do normalization in post-processing
        weight_np = weights.partial_weight(include=norm_preserving_weights)
        totals_dict["np_nominal"] = np.sum(weight_np[gen_selected])

        if self._systematics:
            for systematic in list(weights.variations):
                weights_dict[f"weight_{systematic}"] = weights.weight(modifier=systematic)

                if utils.remove_variation_suffix(systematic) in norm_preserving_weights:
                    var_weight = weights.partial_weight(include=norm_preserving_weights)
                    # modify manually
                    if "Down" in systematic and systematic not in weights._modifiers:
                        var_weight = (
                            var_weight / weights._modifiers[systematic.replace("Down", "Up")]
                        )
                    else:
                        var_weight = var_weight * weights._modifiers[systematic]

                    # need to save total # events for each variation for normalization in post-processing
                    totals_dict[f"np_{systematic}"] = np.sum(var_weight[gen_selected])

        # TEMP: save each individual weight TODO: remove
        for key in weights._weights:
            weights_dict[f"single_weight_{key}"] = weights.partial_weight([key])

        ###################### alpha_S and PDF variations ######################

        if ("HHTobbbb" in dataset or "HHto4B" in dataset) or dataset.startswith("TTTo"):
            scale_weights = get_scale_weights(events)
            if scale_weights is not None:
                weights_dict["scale_weights"] = (
                    scale_weights * weights_dict["weight"][:, np.newaxis]
                )
                totals_dict["np_scale_weights"] = np.sum(
                    (scale_weights * weight_np[:, np.newaxis])[gen_selected], axis=0
                )

        if "HHTobbbb" in dataset or "HHto4B" in dataset:
            pdf_weights = get_pdf_weights(events)
            weights_dict["pdf_weights"] = pdf_weights * weights_dict["weight"][:, np.newaxis]
            totals_dict["np_pdf_weights"] = np.sum(
                (pdf_weights * weight_np[:, np.newaxis])[gen_selected], axis=0
            )

        ###################### Normalization (Step 1) ######################

        weight_norm = self.get_dataset_norm(year, dataset)
        # normalize all the weights to xsec, needs to be divided by totals in Step 2 in post-processing
        for key, val in weights_dict.items():
            weights_dict[key] = val * weight_norm

        # save the unnormalized weight, to confirm that it's been normalized in post-processing
        weights_dict["weight_noxsec"] = weights.weight()

        return weights_dict, totals_dict
