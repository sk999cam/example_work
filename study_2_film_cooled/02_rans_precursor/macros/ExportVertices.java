// ExportVertices.java -- write the solution at every mesh vertex of "fluid" to one CSV,
// for the RANS -> 4DNS initial field (dns/python/rans_to_dns.py).
//
// Columns: Absolute Pressure (Pa), Temperature (K), Velocity[i, j, k] (m/s), X, Y, Z (m).
// Vertex values are STAR's own cell-to-vertex interpolation (boundary vertices take the
// boundary face values: no slip on walls). The mesh vertices are the 4DNS grid points
// (same CGNS), so the DNS side only has to match coordinates. Changes nothing, never saves.
//
// batch: starccm+ -batch macros/ExportVertices.java -jvmargs "-Xmx24g -Dout=<file.csv>" <case>.sim
// The client needs a large Java heap for 50M: with the default heap the 50M export wrote the
// whole file (51,861,474 rows) and then hung on java.lang.OutOfMemoryError.

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;

public class ExportVertices extends StarMacro {

  public void execute() {
    Simulation sim = getActiveSimulation();
    String out = System.getProperty("out");
    if (out == null) {
      throw new IllegalStateException("-Dout=<file.csv> is required");
    }
    Region fluid = sim.getRegionManager().getRegion("fluid");
    PrimitiveFieldFunction vel = (PrimitiveFieldFunction) function(sim, "Velocity");
    List<FieldFunction> ffs = new ArrayList<FieldFunction>(Arrays.asList(
        function(sim, "Absolute Pressure"), function(sim, "Temperature"),
        (FieldFunction) vel.getComponentFunction(0), (FieldFunction) vel.getComponentFunction(1),
        (FieldFunction) vel.getComponentFunction(2)));

    XyzInternalTable t = sim.getTableManager().createTable(XyzInternalTable.class);
    t.setPresentationName("tab_vertices_dns");
    t.setFieldFunctions(ffs);
    t.getParts().setObjects(fluid);
    t.setExtractVertexData(true);
    sim.println("EXPORT iteration " + sim.getSimulationIterator().getCurrentIteration()
        + ", extracting vertex data of region fluid");
    t.extract();
    t.export(out, ",");
    sim.println("EXPORT wrote " + out + " (" + new File(out).length() + " bytes)");
  }

  private static FieldFunction function(Simulation sim, String name) {
    for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
      if (f.getPresentationName().equals(name)) {
        return f;
      }
    }
    throw new IllegalStateException("field function not found: " + name);
  }
}
