// Import.java -- setup doc step 2: import the CGNS volume mesh and save.
//
// batch, new session:
//   starccm+ -batch macros/Import.java -new -np 16 \
//     -jvmargs "-Dmesh=<path>.cgns -Dsim=<tank dir>/<case>.sim"

package macro;

import star.common.*;
import star.base.neo.*;

public class Import extends StarMacro {

  public void execute() {
    execute0();
  }

  private void execute0() {
    Simulation sim = getActiveSimulation();
    String mesh = System.getProperty("mesh");
    String simPath = System.getProperty("sim");
    if (mesh == null || simPath == null) {
      throw new IllegalArgumentException("need -Dmesh=... and -Dsim=...");
    }

    sim.println("Importing " + mesh);
    sim.getImportManager().importMeshFiles(mesh);

    sim.saveState(simPath);
    sim.println("Saved " + simPath);
  }
}
