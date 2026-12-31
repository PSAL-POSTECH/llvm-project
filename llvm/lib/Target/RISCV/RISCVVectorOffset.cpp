//===- RISCVVectorOffset.cpp - Offsets in vector loads and stores ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A unit-stride or whole-register vector load or store of an address an ADDI
// computes takes the ADDI's base, and its immediate as the offset of the word
// in front of the instruction (RISCVMCCodeEmitter). The immediate is an operand
// after the instruction's own, which the machine verifier does not know. An
// ADDI nothing reads any more is removed.
//
//===----------------------------------------------------------------------===//

#include "RISCV.h"
#include "RISCVInstrInfo.h"
#include "RISCVSubtarget.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"

using namespace llvm;

#define DEBUG_TYPE "riscv-vector-offset"

namespace {
class RISCVVectorOffset : public MachineFunctionPass {
public:
  static char ID;
  RISCVVectorOffset() : MachineFunctionPass(ID) {}
  bool runOnMachineFunction(MachineFunction &MF) override;
  StringRef getPassName() const override { return "RISC-V Vector Offset"; }
};
} // namespace

char RISCVVectorOffset::ID = 0;
INITIALIZE_PASS(RISCVVectorOffset, DEBUG_TYPE, "RISC-V Vector Offset", false,
                false)

FunctionPass *llvm::createRISCVVectorOffsetPass() {
  return new RISCVVectorOffset();
}

static bool takesOffset(const MachineInstr &MI) {
  unsigned Opc = MI.getOpcode();
  if (const auto *Pseudo = RISCVVPseudosTable::getPseudoInfo(Opc))
    Opc = Pseudo->BaseInstr;
  switch (Opc) {
  case RISCV::VLE8_V:
  case RISCV::VLE16_V:
  case RISCV::VLE32_V:
  case RISCV::VLE64_V:
  case RISCV::VSE8_V:
  case RISCV::VSE16_V:
  case RISCV::VSE32_V:
  case RISCV::VSE64_V:
  case RISCV::VLM_V:
  case RISCV::VSM_V:
  case RISCV::VL1RE8_V:
  case RISCV::VL1RE16_V:
  case RISCV::VL1RE32_V:
  case RISCV::VL1RE64_V:
  case RISCV::VL2RE8_V:
  case RISCV::VL2RE16_V:
  case RISCV::VL2RE32_V:
  case RISCV::VL2RE64_V:
  case RISCV::VL4RE8_V:
  case RISCV::VL4RE16_V:
  case RISCV::VL4RE32_V:
  case RISCV::VL4RE64_V:
  case RISCV::VL8RE8_V:
  case RISCV::VL8RE16_V:
  case RISCV::VL8RE32_V:
  case RISCV::VL8RE64_V:
  case RISCV::VS1R_V:
  case RISCV::VS2R_V:
  case RISCV::VS4R_V:
  case RISCV::VS8R_V:
    return true;
  default:
    return false;
  }
}

bool RISCVVectorOffset::runOnMachineFunction(MachineFunction &MF) {
  if (!MF.getSubtarget<RISCVSubtarget>().hasVInstructions())
    return false;
  const TargetRegisterInfo *TRI = MF.getSubtarget().getRegisterInfo();
  MachineRegisterInfo &MRI = MF.getRegInfo();
  bool Changed = false;

  for (MachineBasicBlock &MBB : MF) {
    // The registers that hold another's value plus an immediate.
    DenseMap<Register, std::pair<Register, int64_t>> Sums;
    for (MachineInstr &MI : MBB) {
      if (takesOffset(MI)) {
        for (MachineOperand &MO : MI.explicit_uses()) {
          if (!MO.isReg() || !RISCV::GPRRegClass.contains(MO.getReg()))
            continue;
          auto Sum = Sums.find(MO.getReg());
          if (Sum != Sums.end() && isInt<12>(Sum->second.second)) {
            auto [Base, Offset] = Sum->second;
            MRI.clearKillFlags(Base);
            MO.setReg(Base);
            MO.setIsKill(false);
            if (Offset)
              MI.addOperand(MF, MachineOperand::CreateImm(Offset));
            Changed = true;
          }
          break; // the address is the first
        }
        continue;
      }
      std::optional<std::pair<Register, int64_t>> Sum;
      if (MI.getOpcode() == RISCV::ADDI && MI.getOperand(1).isReg() &&
          MI.getOperand(2).isImm() && MI.getOperand(1).getReg() != RISCV::X0) {
        Register Src = MI.getOperand(1).getReg();
        auto Inner = Sums.find(Src);
        Sum = {Src, MI.getOperand(2).getImm()};
        if (Inner != Sums.end())
          Sum = {Inner->second.first, Inner->second.second + Sum->second};
      }
      Sums.remove_if([&](const auto &S) {
        return MI.modifiesRegister(S.first, TRI) ||
               MI.modifiesRegister(S.second.first, TRI);
      });
      if (Sum && !MI.modifiesRegister(Sum->first, TRI))
        Sums[MI.getOperand(0).getReg()] = *Sum;
    }
  }
  if (!Changed)
    return false;

  LivePhysRegs Live(*TRI);
  for (MachineBasicBlock &MBB : MF) {
    Live.clear();
    Live.addLiveOuts(MBB);
    for (MachineInstr &MI : make_early_inc_range(reverse(MBB))) {
      if (MI.getOpcode() == RISCV::ADDI &&
          !MI.getFlag(MachineInstr::FrameSetup) &&
          !MI.getFlag(MachineInstr::FrameDestroy) &&
          !MRI.isReserved(MI.getOperand(0).getReg()) &&
          Live.available(MRI, MI.getOperand(0).getReg())) {
        MI.eraseFromParent();
        continue;
      }
      Live.stepBackward(MI);
    }
  }
  return true;
}
