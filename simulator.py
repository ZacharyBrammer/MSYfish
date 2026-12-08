import os
import pickle
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go  # type: ignore
import streamlit as st

from msy_stocks_rev14_connect import compute_pop_msy
from translate import Translator


#TODO: make it so simulator saves settings on each iteration so you can go back and see it later
class Simulator:
    def __init__(
        self,
        outdir: str,  # output directory
        fishdata: pd.DataFrame,  # dataframe of species data
        speciesIndex: int,  # index of species in fishdata
        iteration: int = 0, # used for resestting iteration number on new object
        bgResource: int | None = None,
    ):
        self.translator = Translator(st.session_state.language)
        self.t = self.translator.translate

        outdir = f"simulations/{st.session_state.id}/{outdir}/"
        self.outdir = outdir

        self.firstSimPath = ""

        # grab data from fishdata array
        species = fishdata['scientific'][speciesIndex]
        species = species.split()
        species = species[0] + '_' + species[1]
        self.species = species
        self.speciesIndex = speciesIndex

        self.iteration = iteration  # current iteration number

        # get species parameters and make relevant calculations
        # asymptotic length
        asympLen = np.zeros(2)
        asympLen[0] = fishdata['Lmean'][speciesIndex]
        asympLen[1] = fishdata['Lstd'][speciesIndex]
        self.asympLen = asympLen

        # growth coefficient
        growthCoef = np.zeros(2)
        growthCoef[0] = fishdata['Kmean'][speciesIndex]
        growthCoef[1] = fishdata['Kstd'][speciesIndex]
        self.growthCoef = growthCoef

        # power (b) of length-weight relationship
        lenWtPower = fishdata['bmean'][speciesIndex] + np.random.randn() * fishdata['bstd'][speciesIndex] / 20
        self.lenWtPower = lenWtPower

        # calculate coefficient (a) of length-weight power relationship based on value of lenWtPower
        sl = np.zeros([2])
        sl[0] = fishdata['slope'][speciesIndex]
        sl[1] = fishdata['inter'][speciesIndex]
        lenWtCoef = 10 ** (sl[0] * self.lenWtPower + sl[1])
        self.lenWtCoef = lenWtCoef

        # maximum age
        maxage = int(fishdata['max age'][speciesIndex])
        self.maxage = maxage

        # set reproduction scaling (from earlier sensitivity experiments (see Fig 2)
        reprodmax = -1. * (np.log10(self.maxage / self.growthCoef[0])) - 0.25 # TODO: mess around with the -0.25 coeffecient (remove, decreaes, increase), maybe change to like 0.75
        reprodmin = -1. * (np.log10(self.maxage / self.growthCoef[0])) - 4.75

        # number of steps for evaluating recruitment rate
        rstep = 48 # TODO: also play around with this, change to match reprodmax change

        # set recruitment values in log space
        reprodstep = np.logspace(reprodmin, reprodmax, rstep)

        # set asymptotic mass and min size for capture
        winf = (self.lenWtCoef * self.asympLen[0] ** self.lenWtPower) / 1000

        # minimum size caught in kg
        minsize = 0.2 * winf
        self.minsize = minsize

        # set background resource value to scale as winf to constrain run time
        if bgResource is None:
            bgResource = np.floor(1e5 * winf ** 1.2) # TODO: try lowering this back down to like 800, see if big species start working right

        self.bgResource = bgResource

        # set file directories if needed
        if not os.path.exists(outdir + species):
            os.makedirs(outdir + species)

        # set up recruitment estimation variables
        recruitmentIndex = 0
        fishingRate = np.zeros([1])

        # initilize model by calculating recruitment rate and max fishing rate
        with st.status(self.t("init_status", "initializing"), expanded=True) as status:
            # If no fishing rate above 0% is sustainable, the recruitment rate was too low.
            # Redo the recruitment search, continuing from the next step up, until a nonzero
            # max fishing rate is found or the recruitment steps run out.
            maxfish = 0.0
            while maxfish == 0.0 and recruitmentIndex < rstep:
                with st.status(self.t("init_status", "estimating_recruitment")) as recruitStatus:
                    rslap = True
                    while rslap:
                        if recruitmentIndex < rstep:
                            reprodper = reprodstep[recruitmentIndex]
                            rslap = compute_pop_msy(outdir=outdir, fishingRates=fishingRate, nstocks=1, species=species, asympLen=asympLen, growthCoef=growthCoef, lenWtCoef=lenWtCoef, lenWtPower=lenWtPower, maxage=maxage, minsize=minsize, reprodper=reprodper, backgroundRes=bgResource,
                                                    msave=False, iteration=0, btarget=1, rptest=True, environ=False, recruitVar=0.0, conn_matrix=np.array(None), rotation=0, nyr=0, sizes=False, minCatch=0, maxCatch=None, temperature=np.array(None), massChance=None, massMort=None, nfished=0)
                            minrec = 1. * reprodper
                            recruitmentIndex += 1
                        else:
                            minrec = 1. * reprodstep[rstep-1]
                            rslap = False

                    recruitStatus.update(
                        label=self.t("init_status", "recruitment_done"),
                        state="complete"
                    )

                with st.status(self.t("init_status", "estimating_max_fish")) as fishStatus:
                    # returns True if the population survives at the given fishing rate (whole percent)
                    def survives(fishPct: int) -> bool:
                        return not compute_pop_msy(outdir=outdir, fishingRates=np.zeros([1]) + fishPct / 100, nstocks=1, species=species, asympLen=asympLen, growthCoef=growthCoef, lenWtCoef=lenWtCoef, lenWtPower=lenWtPower, maxage=maxage, minsize=minsize, reprodper=minrec, backgroundRes=bgResource,
                                                   msave=False, iteration=0, btarget=1, rptest=True, environ=False, recruitVar=0.5, conn_matrix=np.array(None), rotation=0, nyr=0, sizes=False, minCatch=0, maxCatch=None, temperature=np.array(None), massChance=None, massMort=None, nfished=1)

                    # estimate maximum fishing rate to the nearest 1%
                    # Runs at low fishing rates are by far the slowest (the population grows very large),
                    # so instead of stepping up 1% at a time from 0%, start at 8% and double until the
                    # population collapses, then bisect between the highest surviving and lowest collapsing rate.
                    # 0% is never tested: if nothing above 0% survives the max is 0 and the recruitment search
                    # is redone anyway.
                    highSurvive = 0
                    lowCollapse = None
                    fishPct = 8
                    while lowCollapse is None and highSurvive < 100:
                        if survives(fishPct):
                            highSurvive = fishPct
                            fishPct = min(fishPct * 2, 100)
                        else:
                            lowCollapse = fishPct

                    if lowCollapse is not None:
                        while lowCollapse - highSurvive > 1:
                            fishPct = (highSurvive + lowCollapse) // 2
                            if survives(fishPct):
                                highSurvive = fishPct
                            else:
                                lowCollapse = fishPct

                    maxfish = highSurvive / 100

                    fishStatus.update(
                        label=self.t("init_status", "max_fish_done"),
                        state="complete"
                    )

            self.minrec = minrec
            self.maxfish = maxfish

            status.update(
                label=self.t("init_status", "initialized"),
                state="complete",
                expanded=False
            )
        
        self.popDat: Dict[str, str] = {}
        self.plots: List[go.Figure] = []

    def change_outdir(
        self,
        outdir: str # new path for simulation outputs
    ):
        outdir = f"simulations/{st.session_state.id}/{outdir}/"
        self.outdir = outdir

        # Update iteration counter so file names are less confusing
        self.iteration = 0

        # set file directories if needed
        if not os.path.exists(outdir + self.species):
            os.makedirs(outdir + self.species)

    def simulate(
        self,
        connectivity: np.ndarray,  # connectivity matrix, will be None if not included
        stocks: int,  # number of stocks
        years: int,  # number of years per simulation
        fishingRate: float,  # fishing rate as a percentage of biomass
        rotationRate: int,
        sizes: bool,  # enable catch size ranges
        minCatch: float,  # minimum length of fish to catch
        maxCatch: float | None,  # maximum length of fish ot catch
        temperature: np.ndarray,  # temperature of water per year, will be None if disabled
        massChance: float | None,  # yearly chance of a mass mortality event
        massMort: float | None,  # proportion of population to die in mass mortality event
        prodScale: float,
        bgResource: int | None = None,
    ):
        # set fishing rate array
        fishingRates = np.full(stocks, fishingRate / 100)

        if bgResource is None:
            bgResource = self.bgResource

        # run simulation
        compute_pop_msy(outdir=self.outdir, fishingRates=fishingRates, nstocks=stocks, species=self.species, asympLen=self.asympLen, growthCoef=self.growthCoef, lenWtCoef=self.lenWtCoef, lenWtPower=self.lenWtPower, maxage=self.maxage, minsize=self.minsize, reprodper=self.minrec, backgroundRes=bgResource,
                        msave=True, iteration=self.iteration, btarget=0, rptest=False, environ=True, recruitVar=0.5, conn_matrix=connectivity, rotation=rotationRate, nyr=years, sizes=sizes, minCatch=minCatch, maxCatch=maxCatch, temperature=temperature, massChance=massChance, massMort=massMort, nfished=stocks, prodScale=prodScale)
        self.iteration += 1

    #TODO: Fix this, change when saving/loading is done
    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("translator", None)
        state.pop("t", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        from translate import Translator
        import streamlit as st
        self.translator = Translator(st.session_state.language)
        self.t = self.translator.translate

    @classmethod
    def load(
        cls,
        sessionId: str
    ) -> list["Simulator"]:
        # Check if file exists for this user, if not return empty list
        path = f"simulations/{sessionId}/sims.pkl"
        if not os.path.exists(path):
            return []
        
        # Rehydrate objects from file
        with open(path, "rb") as f:
            sims = pickle.load(f)
        
        return sims

    @classmethod
    def save(
        cls,
        sessionId: str,
        sims: list["Simulator"]
    ):
        path = f"simulations/{sessionId}/"
        os.makedirs(path, exist_ok=True)
        savePath = os.path.join(path, "sims.pkl")
        
        with open(savePath, "wb") as f:
            pickle.dump(sims, f)
