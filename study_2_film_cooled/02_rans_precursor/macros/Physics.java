// Physics.java -- setup doc step 7: physics continuum on region "fluid".
//
// 3D, steady, ideal gas, coupled flow + energy, RANS k-omega SST, all-y+,
// Gamma-ReTheta transition (Langtry-Menter; keeps the approach layer laminar
// at the inlet Tu of 1 %, which plain SST let go transitional from x/D ~ -6).
// Safe to re-run on a solved sim: enabling a model that is on is a no-op, and
// initial conditions only apply to fields that are not solved yet.
// Constant properties, reference pressure and initial conditions from the
// top-level case_params.txt. Values are set in the default (SI) units and
// read back with their units into starccm/<sim name>/physics.txt.
// Saves the sim in place.
//
// batch: starccm+ -batch macros/Physics.java <case>.sim

package macro;

import java.io.*;
import java.util.*;
import star.common.*;
import star.base.neo.*;
import star.metrics.*;
import star.material.*;
import star.flow.*;
import star.energy.*;
import star.coupledflow.*;
import star.turbulence.*;
import star.kwturb.*;

public class Physics extends StarMacro {

  // ---- case_params.txt
  static final double MU     = 2.5e-4;     // Pa s, constant
  static final double MW     = 28.956;     // kg/kmol
  static final double CP     = 1005.0;     // J/kg K
  static final double K      = 0.349;      // W/m K (Pr 0.72)
  static final double P_REF  = 76596.2;    // Pa, freestream static
  static final double T_MIN  = 100.0;      // K, solver limiters
  static final double T_MAX  = 400.0;
  static final double T_INIT = 296.3;      // K, freestream static
  static final double U_INIT = 86.28;      // m/s
  static final double TI     = 0.01;       // initial turbulence intensity
  static final double TVR    = 10.0;       // initial viscosity ratio

  private final StringBuilder log = new StringBuilder();

  public void execute() {
    execute0();
  }

  private void execute0() {
    Simulation sim = getActiveSimulation();
    Region region = sim.getRegionManager().getRegion("fluid");

    PhysicsContinuum pc = (PhysicsContinuum) sim.getContinuumManager().hasObject("Physics 1");
    if (pc == null) {
      pc = sim.getContinuumManager().createContinuum(PhysicsContinuum.class);
      pc.setPresentationName("Physics 1");
    }
    region.setPhysicsContinuum(pc);

    pc.enable(ThreeDimensionalModel.class);
    pc.enable(SteadyModel.class);
    pc.enable(SingleComponentGasModel.class);
    pc.enable(CoupledFlowModel.class);
    pc.enable(IdealGasModel.class);
    pc.enable(CoupledEnergyModel.class);
    pc.enable(TurbulentModel.class);
    pc.enable(RansTurbulenceModel.class);
    pc.enable(KOmegaTurbulence.class);
    pc.enable(SstKwTurbModel.class);
    pc.enable(KwAllYplusWallTreatment.class);
    pc.enable(GammaReThetaTransitionModel.class);

    // ---- material
    Gas gas = (Gas) pc.getModelManager().getModel(SingleComponentGasModel.class).getMaterial();
    MaterialPropertyManager props = gas.getMaterialProperties();
    constantProperty(props, DynamicViscosityProperty.class, MU, "dynamic viscosity");
    constantProperty(props, MolecularWeightProperty.class, MW, "molecular weight");
    MaterialProperty cpProp = props.getMaterialProperty(SpecificHeatProperty.class);
    cpProp.setMethod(ConstantSpecificHeat.class);     // ideal-gas cp has its own method
    set(((ConstantSpecificHeat) cpProp.getMethod()).getQuantity(), CP, "specific heat");
    constantProperty(props, ThermalConductivityProperty.class, K, "thermal conductivity");

    // ---- reference values
    ReferenceValueManager ref = pc.getReferenceValues();
    set(ref.get(ReferencePressure.class), P_REF, "reference pressure");
    set(ref.get(MinimumAllowableTemperature.class), T_MIN, "min allowable T");
    set(ref.get(MaximumAllowableTemperature.class), T_MAX, "max allowable T");

    // ---- initial conditions
    ContinuumConditionManager ic = pc.getInitialConditions();
    set(ic.get(InitialPressureProfile.class).getMethod(ConstantScalarProfileMethod.class)
        .getQuantity(), 0.0, "initial pressure (gauge)");
    set(ic.get(StaticTemperatureProfile.class).getMethod(ConstantScalarProfileMethod.class)
        .getQuantity(), T_INIT, "initial static T");
    VectorPhysicalQuantity v = ic.get(VelocityProfile.class)
        .getMethod(ConstantVectorProfileMethod.class).getQuantity();
    v.setComponents(U_INIT, 0.0, 0.0);
    log.append(String.format("%-26s %s %s%n", "initial velocity",
        v.getInternalVector(), v.getUnits().getPresentationName()));
    ic.get(KwTurbSpecOption.class).setSelected(KwTurbSpecOption.Type.INTENSITY_VISCOSITY_RATIO);
    set(ic.get(TurbulenceIntensityProfile.class).getMethod(ConstantScalarProfileMethod.class)
        .getQuantity(), TI, "initial turb. intensity");
    set(ic.get(TurbulentViscosityRatioProfile.class).getMethod(ConstantScalarProfileMethod.class)
        .getQuantity(), TVR, "initial viscosity ratio");

    log.insert(0, "continuum '" + pc.getPresentationName() + "' models:\n"
        + modelList(pc) + "\n");
    write(sim, "physics.txt");

    sim.saveState(sim.getSessionDir() + File.separator
        + sim.getPresentationName() + ".sim");
  }

  private void constantProperty(MaterialPropertyManager props,
      Class<? extends MaterialProperty> cls, double value, String label) {
    MaterialProperty p = props.getMaterialProperty(cls);
    p.setMethod(ConstantMaterialPropertyMethod.class);
    set(((ConstantMaterialPropertyMethod) p.getMethod()).getQuantity(), value, label);
  }

  private void set(ScalarPhysicalQuantity q, double value, String label) {
    q.setValue(value);
    log.append(String.format("%-26s %-12.6g %s%n", label,
        q.getInternalValue(), q.getUnits().getPresentationName()));
  }

  private String modelList(PhysicsContinuum pc) {
    StringBuilder sb = new StringBuilder();
    for (Model m : pc.getModelManager().getObjects()) {
      sb.append("  " + m.getPresentationName() + "\n");
    }
    return sb.toString();
  }

  private void write(Simulation sim, String name) {
    sim.println(log.toString());
    File file = new File(new File(resolvePath(".."), sim.getPresentationName()), name);
    try (PrintWriter pw = new PrintWriter(new FileWriter(file))) {
      pw.print(log.toString());
    } catch (IOException e) {
      sim.println("Could not write " + file.getPath() + ": " + e);
    }
  }
}
