import cocotb
from pyuvm import uvm_test, uvm_root
from tb.components.env import FIFOEnv
from tb.sequences.sequence import FIFOSequence
from tb.sequences.online_sequence import OnlineFIFOSequence
from cocotb.clock import Clock


class FIFOTest(uvm_test):
    def build_phase(self):
        self.env = FIFOEnv("env", self)

    async def run_phase(self):
        self.raise_objection()

        # =====================================================
        # BASELINE MODE (CRV/CDV comparison)
        # =====================================================
        #seq = FIFOSequence("seq", total_budget=200, use_hybrid=False)

        # =====================================================
        # HYBRID MODE (ML pool -> software-tracked-state gap filling)
        # Budget matches the CRV/CDV baseline exactly, per paper's
        # Table II testcase counts: 36, 54, 72, 108, 144
        # =====================================================
        # seq = FIFOSequence("seq", total_budget=180, use_hybrid=True)

        # =====================================================
        # ONLINE MODE (iterative RF retraining + two-role gap analyzer)
        # All tunables (batch size, total budget, cluster ratio,
        # stagnation window/threshold, analyzer enable flags) come
        # from online/online_config.py, not from arguments here.
        # Pass total_budget explicitly only if you want to override
        # online_config.TOTAL_BUDGET for a specific run.
        # =====================================================
        seq = OnlineFIFOSequence("seq")

        await seq.start(self.env.agent.seqr)
        self.drop_objection()


@cocotb.test()
async def run_test(dut):
    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())
    await uvm_root().run_test("FIFOTest")