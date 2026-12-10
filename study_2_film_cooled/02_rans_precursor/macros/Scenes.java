// Scenes.java -- pre-run scenes: domain, surface and section meshes, mesh
// quality. Creates derived parts and scenes (skips any that already exist),
// saves the sim, and writes a PNG of each view to starccm/<sim name>/scenes/.
//
// Coordinates: x streamwise, y spanwise (period 0.0465 m), z wall-normal;
// plate at z = 0, hole exit at the origin, hole below the plate.
//
// batch: starccm+ -batch macros/Scenes.java <case>.sim
//        add -jvmargs -Dsave=false to render images without saving

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.vis.*;

public class Scenes extends StarMacro {

  static final double D = 0.00775;          // metering hole diameter (m)
  static final int W = 1600, H = 1000;      // image size (px)

  private Simulation sim;
  private Region fluid;
  private BoundaryManager bm;
  private File outDir;

  public void execute() {
    execute0();
  }

  private void execute0() {
    sim = getActiveSimulation();
    fluid = sim.getRegionManager().getRegion("fluid");
    bm = fluid.getBoundaryManager();
    outDir = new File(new File(resolvePath(".."), sim.getPresentationName()), "scenes");
    outDir.mkdirs();

    PlaneSection yCut = plane("section_y0", new double[] {0, 0, 0}, new double[] {0, 1, 0});
    PlaneSection xCut = plane("section_x0", new double[] {0, 0, 0}, new double[] {1, 0, 0});
    ThresholdPart lowVc = threshold("cells_volume_change_below_0.3", "Volume Change", 0.0, 0.3);

    List<Boundary> all = new ArrayList<Boundary>(bm.getBoundaries());
    List<Boundary> walls = Arrays.asList(bm.getBoundary("plate_wall"), bm.getBoundary("hole_wall"));

    // 01 domain, boundaries coloured by family (fs_top as outline only)
    Scene s = scene("01 Domain");
    if (s != null) {
      List<Boundary> solid = new ArrayList<Boundary>();
      for (Boundary b : all) {
        if (!b.getPresentationName().equals("fs_top")
            && !b.getPresentationName().contains("[")
            && !b.getPresentationName().startsWith("periodic_y")) {
          solid.add(b);
        }
      }
      PartDisplayer surf = parts(s, "boundaries", solid, true, false);
      surf.setColorMode(PartColorMode.PART);
      parts(s, "outline", all, false, false).setOutline(true);
      view(s, new double[] {0.034, 0, 0.0}, new double[] {-0.9, -1.4, 0.9}, 0.14);
      print(s, "01_domain");
    }

    // 02 surface mesh on the plate and hole, from above
    s = scene("02 Plate and hole mesh");
    if (s != null) {
      parts(s, "walls", walls, true, true);
      view(s, new double[] {0.01, 0, 0}, new double[] {0, 0, 1}, 3.5 * D, new double[] {0, 1, 0});
      print(s, "02_plate_hole_mesh_top");
      view(s, new double[] {-0.03, 0, -0.03}, new double[] {-0.8, -1.2, -0.6}, 6.0 * D);
      print(s, "02_hole_mesh_from_below");
    }

    // 03 centreline section mesh
    s = scene("03 Centreline mesh");
    if (s != null) {
      parts(s, "section", Arrays.asList(yCut), true, true);
      view(s, new double[] {0.034, 0, 0.001}, new double[] {0, -1, 0}, 0.1);
      print(s, "03_centreline_mesh");
      view(s, new double[] {0.004, 0, -0.006}, new double[] {0, -1, 0}, 1.6 * D);
      print(s, "03_centreline_mesh_hole");
      view(s, new double[] {0.017, 0, 0.0}, new double[] {0, -1, 0}, 0.4 * D);
      print(s, "03_centreline_mesh_exit_zoom");
    }

    // 04 spanwise section through the hole exit
    s = scene("04 Spanwise mesh x=0");
    if (s != null) {
      parts(s, "section", Arrays.asList(xCut), true, true);
      view(s, new double[] {0, 0, -0.002}, new double[] {1, 0, 0}, 1.2 * D);
      print(s, "04_spanwise_mesh_x0");
    }

    // 05-07 mesh quality on the centreline section
    quality("05 Volume change", "Volume Change", yCut, 0.0, 1.0);
    quality("06 Skewness angle", "Skewness Angle", yCut, 0.0, 70.0);
    quality("07 Cell quality", "Cell Quality", yCut, 0.0, 1.0);

    // 08 where the volume change is low, in 3D with the walls for context
    s = scene("08 Low volume change cells");
    if (s != null) {
      ScalarDisplayer sd = s.getDisplayerManager().createScalarDisplayer("low cells");
      sd.getInputParts().setObjects(lowVc);
      sd.getScalarDisplayQuantity().setFieldFunction(function("Volume Change"));
      sd.getScalarDisplayQuantity().setRangeMin(0.0);
      sd.getScalarDisplayQuantity().setRangeMax(0.3);
      sd.setFillMode(ScalarFillMode.CELL_FILLED);
      PartDisplayer ctx = parts(s, "walls", walls, true, false);
      ctx.setOpacity(0.25);
      view(s, new double[] {0.004, 0, 0.03}, new double[] {-0.9, -1.4, 0.7}, 0.05);
      print(s, "08_low_volume_change_cells");
      sim.println("cells with volume change < 0.3: " + lowVc.getEstimatedNumberOfCells());
    }

    if (!"false".equals(System.getProperty("save"))) {
      sim.saveState(sim.getSessionDir() + File.separator
          + sim.getPresentationName() + ".sim");
    }
  }

  private void quality(String name, String ff, Part part, double lo, double hi) {
    Scene s = scene(name);
    if (s == null) {
      return;
    }
    ScalarDisplayer sd = s.getDisplayerManager().createScalarDisplayer(ff);
    sd.getInputParts().setObjects(part);
    sd.getScalarDisplayQuantity().setFieldFunction(function(ff));
    sd.getScalarDisplayQuantity().setRangeMin(lo);
    sd.getScalarDisplayQuantity().setRangeMax(hi);
    sd.setFillMode(ScalarFillMode.CELL_FILLED);
    String file = name.replace(' ', '_').toLowerCase();
    view(s, new double[] {0.034, 0, 0.001}, new double[] {0, -1, 0}, 0.1);
    print(s, file);
    view(s, new double[] {0.004, 0, -0.006}, new double[] {0, -1, 0}, 1.6 * D);
    print(s, file + "_hole");
  }

  // New empty scene, or null if a scene of that name exists already.
  private Scene scene(String name) {
    if (sim.getSceneManager().hasObject(name) != null) {
      sim.println("scene exists, skipped: " + name);
      return null;
    }
    Scene s = sim.getSceneManager().createScene();
    s.setPresentationName(name);
    return s;
  }

  private PartDisplayer parts(Scene s, String name, Collection<? extends NamedObject> objs,
      boolean surface, boolean mesh) {
    PartDisplayer pd = s.getDisplayerManager().createPartDisplayer(name);
    pd.getInputParts().setObjects(objs);
    pd.setSurface(surface);
    pd.setMesh(mesh);
    pd.setOutline(false);
    return pd;
  }

  private PlaneSection plane(String name, double[] origin, double[] normal) {
    PlaneSection p = (PlaneSection) sim.getPartManager().hasObject(name);
    if (p == null) {
      p = sim.getPartManager().createPlaneSection();
      p.setPresentationName(name);
    }
    p.getInputParts().setObjects(fluid);
    p.setOrigin(new DoubleVector(origin));
    p.setOrientation(new DoubleVector(normal));
    return p;
  }

  private ThresholdPart threshold(String name, String ff, double lo, double hi) {
    ThresholdPart t = (ThresholdPart) sim.getPartManager().hasObject(name);
    if (t == null) {
      t = sim.getPartManager().createThresholdPart();
      t.setPresentationName(name);
    }
    t.getInputParts().setObjects(fluid);
    t.setFieldFunction(function(ff));
    t.setMode(ThresholdMode.BETWEEN_TAG);
    t.setRange(new DoubleVector(new double[] {lo, hi}));
    return t;
  }

  // Parallel projection looking at `focal` from direction `dir`, half-height `scale`.
  private void view(Scene s, double[] focal, double[] dir, double scale) {
    double[] up = Math.abs(dir[2]) > 0.99 ? new double[] {0, 1, 0} : new double[] {0, 0, 1};
    view(s, focal, dir, scale, up);
  }

  private void view(Scene s, double[] focal, double[] dir, double scale, double[] up) {
    double n = Math.sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    double[] pos = new double[3];
    for (int i = 0; i < 3; i++) {
      pos[i] = focal[i] + dir[i] / n * 1.0;    // 1 m back; parallel projection
    }
    s.getCurrentView().setInput(new DoubleVector(focal), new DoubleVector(pos),
        new DoubleVector(up), scale, 1);
  }

  private void print(Scene s, String file) {
    File f = new File(outDir, file + ".png");
    s.printAndWait(f.getPath(), 1, W, H);
    sim.println("wrote " + f.getPath());
  }

  private FieldFunction function(String presentationName) {
    for (FieldFunction f : sim.getFieldFunctionManager().getObjects()) {
      if (f.getPresentationName().equals(presentationName)) {
        return f;
      }
    }
    throw new IllegalStateException("field function not found: " + presentationName);
  }
}
