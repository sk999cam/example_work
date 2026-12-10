// TuneBR.java -- tune the coolant reservoir p0 to BR = -Dbr (default 1.0; mdot_coolant =
// 3.664e-3 kg/s x BR) by running the open sim in blocks. -Dbr is the only RC-S11 addition
// (plus the tunebr.* result properties that BrSweep.java reads).
//
// Prints the physics models first and stops if the Gamma-ReTheta transition
// model is not on. Each block runs -Dblock iterations (default 300). It reads
// mdot_coolant 100 iterations before the end of the block and at the end, then
// sets p0 = p_e + (p0 - p_e) (mdot_target / mdot)^2. That is the rans_5M fit
// mdot^2 = k (p0 - p_e) with p_e = 760.7 Pa gauge; k is re-fitted every block.
// Stops when BR is within -Dtol (default 0.003) and mdot changed by less than
// 0.1 % over the last 100 iterations, or after -DmaxBlocks (default 8).
// Saves the sim in place after every block.
//
// batch: starccm+ -batch macros/TuneBR.java -np 8 <case>.sim

package macro;

import java.io.File;
import star.common.*;
import star.base.report.*;
import star.flow.*;

public class TuneBR extends StarMacro {

  static final double MDOT_BR1 = 3.664e-3;      // kg/s, BR = 1 (case_params.txt)
  static final double P_E = 760.7;              // Pa gauge, rans_5M fit
  static double MDOT_TARGET = MDOT_BR1;         // kg/s, MDOT_BR1 * -Dbr

  public void execute() {
    Simulation sim = getActiveSimulation();
    double brTarget = Double.parseDouble(System.getProperty("br", "1.0"));
    MDOT_TARGET = MDOT_BR1 * brTarget;
    sim.println("TUNE target BR " + brTarget + ", mdot " + MDOT_TARGET + " kg/s");
    int block = Integer.parseInt(System.getProperty("block", "300"));
    int maxBlocks = Integer.parseInt(System.getProperty("maxBlocks", "8"));
    double tol = Double.parseDouble(System.getProperty("tol", "0.003"));

    boolean grt = false;
    for (PhysicsContinuum pc : sim.getContinuumManager().getObjectsOf(PhysicsContinuum.class)) {
      for (Model m : pc.getModelManager().getObjects()) {
        sim.println("TUNE model " + pc.getPresentationName() + ": " + m.getPresentationName()
            + " [" + m.getClass().getSimpleName() + "]");
        grt |= m.getClass().getSimpleName().equals("GammaReThetaTransitionModel");
      }
    }
    if (!grt) {
      throw new IllegalStateException("Gamma-ReTheta transition model is not on");
    }
    sim.println("TUNE Gamma-ReTheta transition model: on");

    ScalarPhysicalQuantity p0 = sim.getRegionManager().getRegion("fluid").getBoundaryManager()
        .getBoundary("reservoir_inlet").getValues().get(TotalPressureProfile.class)
        .getMethod(ConstantScalarProfileMethod.class).getQuantity();
    Report mdot = sim.getReportManager().getReport("mdot_coolant");
    SimulationIterator it = sim.getSimulationIterator();
    String path = sim.getSessionDir() + File.separator + sim.getPresentationName() + ".sim";

    sim.println("TUNE start: iteration " + it.getCurrentIteration() + ", p0 "
        + p0.getInternalValue() + " Pa, BR " + br(mdot));
    for (int b = 1; b <= maxBlocks; b++) {
      if (block > 100) {
        it.step(block - 100);
      }
      double m1 = Math.abs(mdot.getReportMonitorValue());
      it.step(100);
      double m2 = Math.abs(mdot.getReportMonitorValue());
      double p = p0.getInternalValue();
      double settle = Math.abs(m2 - m1) / m2;
      double err = m2 / MDOT_TARGET - 1.0;
      boolean done = Math.abs(err) < tol && settle < 1e-3;
      double pNew = P_E + (p - P_E) * Math.pow(MDOT_TARGET / m2, 2);
      sim.println(String.format(
          "TUNE block %d: iteration %d, p0 %.1f Pa, mdot %.5e kg/s, BR %.4f, "
          + "change over last 100 it %.2e%s",
          b, it.getCurrentIteration(), p, m2, m2 / MDOT_TARGET, settle,
          done ? ", converged" : String.format(", next p0 %.1f Pa", pNew)));
      if (!done) {
        p0.setValue(Math.round(pNew * 10.0) / 10.0);
      }
      sim.saveState(path);
      // read by BrSweep.java (same JVM)
      System.setProperty("tunebr.blocks", Integer.toString(b));
      System.setProperty("tunebr.converged", Boolean.toString(done));
      if (done) {
        sim.println("TUNE done: p0 " + p + " Pa gauge");
        return;
      }
    }
    sim.println("TUNE stopped after " + maxBlocks + " blocks, not converged; p0 now "
        + p0.getInternalValue() + " Pa");
  }

  private String br(Report r) {
    return String.format("%.4f", Math.abs(r.getReportMonitorValue()) / MDOT_TARGET);
  }
}
