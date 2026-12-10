// Periodic.java -- setup doc step 5: translational periodic interface
// periodic_ym <-> periodic_yp (expected translation (0, 0.0465, 0) m).
// Saves the sim in place.
//
// batch: starccm+ -batch macros/Periodic.java <case>.sim

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;

public class Periodic extends StarMacro {

  public void execute() {
    execute0();
  }

  private void execute0() {
    Simulation sim = getActiveSimulation();
    InterfaceManager im = sim.getInterfaceManager();

    // reuse an existing interface (STAR may have suffixed the name)
    BoundaryInterface bi = null;
    for (Interface i : im.getObjects()) {
      if (i.getPresentationName().startsWith("periodic_y")) {
        bi = (BoundaryInterface) i;
      }
    }
    if (bi == null) {
      BoundaryManager bm = sim.getRegionManager().getRegion("fluid").getBoundaryManager();
      bi = im.createBoundaryInterface(
          bm.getBoundary("periodic_ym"), bm.getBoundary("periodic_yp"), "periodic_y");
    }
    bi.setPresentationName("periodic_y");
    bi.getTopology().setSelected(InterfaceConfigurationOption.Type.PERIODIC);
    bi.getPeriodicTransform().getPeriodicityOption()
        .setSelected(PeriodicityOption.Type.TRANSLATION);
    bi.getConnectivity().setSelected(InterfaceConnectivityOption.Type.CONFORMAL);

    // intersect now (otherwise STAR does it at solution initialization)
    im.initializeInterfaces(new ArrayList<Interface>(Arrays.asList(bi)));

    sim.println("periodic_y: periodic " + bi.isPeriodic()
        + ", intersected " + bi.isIntersected()
        + ", conformal " + bi.isConformal()
        + ", translation " + bi.getPeriodicTransform().getTranslationVector()
        + ", area matched " + bi.getPercentAreaMatched0()
        + " % / " + bi.getPercentAreaMatched1() + " %");

    sim.saveState(sim.getSessionDir() + File.separator
        + sim.getPresentationName() + ".sim");
  }
}
