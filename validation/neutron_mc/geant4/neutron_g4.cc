// Geant4 + NCrystal reference for the neutron scatter solver: one view of a voxel phantom in a parallel neutron beam.
//
//   neutron_g4 <scene.txt> <histories> <seed> <out_prefix>
//
// Physics: QGSP_BIC_HP (neutron absorption and everything above 2 eV from G4NDL), with NCrystal taking over the
// hadronic elastic process below 2 eV (G4NCrystal::install): Bragg, incoherent elastic and inelastic scattering of
// the NCrystal materials. Every particle but the neutron is killed at creation. The world is vacuum; the panel is a
// thin vacuum slab that records every neutron entering it at its pixel, as primary (direction and energy of the
// source) or scattered, with weight 1 (an ideal counting detector). Writes <out_prefix>_scatter.bin and
// <out_prefix>_primary.bin (float64, rows x channels) and <out_prefix>_info.txt.

#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4Neutron.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4ThreeVector.hh"
#include "G4Track.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QGSP_BIC_HP.hh"
#include "Randomize.hh"
#include "G4NCrystal/G4NCrystal.hh"

namespace {

struct Run {
  int r, c, s0, s1, m;
  double density;
};

struct Scene {
  int nr = 0, nc = 0, ns = 0;
  double dx = 0, dy = 0, dz = 0;
  G4ThreeVector beam, u, v, n, panel_center;
  int rows = 0, cols = 0;
  double drow = 0, dcol = 0, row_offset = 0, col_offset = 0, axis_detector_dist = 0;
  double emin_ev = 0, emax_ev = 0, kt_ev = 0;
  std::vector<std::string> materials;
  std::vector<Run> runs;
};

Scene gScene;
std::vector<double> gScatter, gPrimary;
G4LogicalVolume* gPanel = nullptr;

G4ThreeVector read3(std::istringstream& s) {
  double a, b, c;
  s >> a >> b >> c;
  return G4ThreeVector(a, b, c);
}

Scene readScene(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  Scene sc;
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream s(line);
    std::string key;
    s >> key;
    if (key == "grid") s >> sc.nr >> sc.nc >> sc.ns >> sc.dx >> sc.dy >> sc.dz;
    else if (key == "beam") sc.beam = read3(s);
    else if (key == "u") sc.u = read3(s);
    else if (key == "v") sc.v = read3(s);
    else if (key == "n") sc.n = read3(s);
    else if (key == "panel_center") sc.panel_center = read3(s);
    else if (key == "panel") s >> sc.rows >> sc.cols >> sc.drow >> sc.dcol >> sc.row_offset >> sc.col_offset;
    else if (key == "axis_detector_dist") s >> sc.axis_detector_dist;
    else if (key == "energy_ev") s >> sc.emin_ev >> sc.emax_ev >> sc.kt_ev;
    else if (key == "materials") { int m; s >> m; sc.materials.resize(m); }
    else if (key == "material") { int m; std::string cfg; s >> m >> cfg; sc.materials[m] = cfg; }
    else if (key == "runs") {
      int k;
      s >> k;
      for (int i = 0; i < k; ++i) {
        Run r;
        f >> r.r >> r.c >> r.s0 >> r.s1 >> r.m >> r.density;
        sc.runs.push_back(r);
      }
    }
  }
  return sc;
}

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    const Scene& sc = gScene;
    auto* vacuum = G4NistManager::Instance()->FindOrBuildMaterial("G4_Galactic");
    auto* world = new G4LogicalVolume(new G4Box("world", 50 * cm, 50 * cm, 50 * cm), vacuum, "world");
    auto* worldPV = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
    // one G4 material per (material, density)
    std::map<std::string, G4Material*> made;
    auto* box = new G4Box("cell", 0.5 * sc.dx * cm, 0.5 * sc.dy * cm, 0.5 * sc.dz * cm);
    (void)box;
    int copy = 0;
    for (const Run& r : sc.runs) {
      std::ostringstream cfg;
      cfg << sc.materials[r.m] << ";density=" << r.density << "gcm3";
      G4Material*& mat = made[cfg.str()];
      if (!mat) mat = G4NCrystal::createMaterial(cfg.str());
      const double len = (r.s1 - r.s0) * sc.dz;
      auto* solid = new G4Box("run", 0.5 * sc.dx * cm, 0.5 * sc.dy * cm, 0.5 * len * cm);
      auto* lv = new G4LogicalVolume(solid, mat, "run");
      // recon frame: x along columns, y along rows, z along slices, centered on the axis
      const double x = (r.c - 0.5 * (sc.nc - 1)) * sc.dx;
      const double y = (r.r - 0.5 * (sc.nr - 1)) * sc.dy;
      const double z = (0.5 * (r.s0 + r.s1) - 0.5 * sc.ns) * sc.dz;
      new G4PVPlacement(nullptr, G4ThreeVector(x, y, z) * cm, lv, "run", world, false, copy++);
    }
    // the panel: a thin vacuum slab, local x = u, y = v, z = u x v (= -n: the panel frame u, v, n is left-handed)
    auto* panelSolid = new G4Box("panel", 20 * cm, 20 * cm, 0.5 * um);
    gPanel = new G4LogicalVolume(panelSolid, vacuum, "panel");
    auto* rot = new G4RotationMatrix();
    rot->rotateAxes(sc.u, sc.v, sc.u.cross(sc.v));
    rot->invert();  // G4PVPlacement takes the frame rotation
    new G4PVPlacement(rot, (sc.panel_center - 0.5 * um / cm * sc.n) * cm, gPanel, "panel", world, false, 0);
    return worldPV;
  }
};

class Generator : public G4VUserPrimaryGeneratorAction {
 public:
  Generator() : gun_(1) { gun_.SetParticleDefinition(G4Neutron::Definition()); }
  void GeneratePrimaries(G4Event* event) override {
    const Scene& sc = gScene;
    const double hu = 0.5 * sc.cols * sc.dcol, hv = 0.5 * sc.rows * sc.drow;
    const double u0 = (2 * G4UniformRand() - 1) * hu - sc.col_offset;
    const double v0 = (2 * G4UniformRand() - 1) * hv - sc.row_offset;
    const double half = 0.5 * std::max({sc.nc * sc.dx, sc.nr * sc.dy, sc.ns * sc.dz});
    const double upstream = sc.axis_detector_dist + 4 * half;
    const G4ThreeVector p = sc.panel_center + u0 * sc.u + v0 * sc.v - upstream * sc.beam;
    // Maxwellian flux spectrum E exp(-E / kT): a Gamma(2, kT) variate inside the tabulated range
    double e;
    do {
      e = -sc.kt_ev * std::log(G4UniformRand() * G4UniformRand());
    } while (e < sc.emin_ev || e > sc.emax_ev);
    gun_.SetParticlePosition(p * cm);
    gun_.SetParticleMomentumDirection(sc.beam);
    gun_.SetParticleEnergy(e * eV);
    gun_.GeneratePrimaryVertex(event);
  }

 private:
  G4ParticleGun gun_;
};

class Stepping : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* step) override {
    auto* post = step->GetPostStepPoint();
    if (post->GetStepStatus() != fGeomBoundary) return;
    auto* pv = post->GetPhysicalVolume();
    if (!pv || pv->GetLogicalVolume() != gPanel) return;
    G4Track* track = step->GetTrack();
    track->SetTrackStatus(fStopAndKill);
    const Scene& sc = gScene;
    const G4ThreeVector d = post->GetPosition() / cm - sc.panel_center;
    const double u = d.dot(sc.u) + sc.col_offset, v = d.dot(sc.v) + sc.row_offset;
    const int col = static_cast<int>(std::floor((u + 0.5 * sc.cols * sc.dcol) / sc.dcol));
    const int row = static_cast<int>(std::floor((v + 0.5 * sc.rows * sc.drow) / sc.drow));
    if (col < 0 || col >= sc.cols || row < 0 || row >= sc.rows) return;
    const bool unscattered = track->GetParentID() == 0 &&
                             (post->GetMomentumDirection() - track->GetVertexMomentumDirection()).mag() < 1e-12 &&
                             std::abs(post->GetKineticEnergy() - track->GetVertexKineticEnergy()) <
                                 1e-12 * track->GetVertexKineticEnergy();
    (unscattered ? gPrimary : gScatter)[row * sc.cols + col] += 1.0;
  }
};

class Stacking : public G4UserStackingAction {
 public:
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* track) override {
    return track->GetDefinition() == G4Neutron::Definition() ? fUrgent : fKill;
  }
};

class Actions : public G4VUserActionInitialization {
 public:
  void Build() const override {
    SetUserAction(new Generator);
    SetUserAction(new Stepping);
    SetUserAction(new Stacking);
  }
};

void writeImage(const std::string& path, const std::vector<double>& image) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(image.data()), image.size() * sizeof(double));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: neutron_g4 <scene.txt> <histories> <seed> <out_prefix>\n";
    return 1;
  }
  gScene = readScene(argv[1]);
  const long long histories = std::stoll(argv[2]);
  const long seed = std::stol(argv[3]);
  const std::string out = argv[4];
  G4Random::setTheSeed(seed);
  gScatter.assign(gScene.rows * gScene.cols, 0.0);
  gPrimary.assign(gScene.rows * gScene.cols, 0.0);
  auto* rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::SerialOnly);
  rm->SetUserInitialization(new Detector);
  auto* physics = new QGSP_BIC_HP(0);
  rm->SetUserInitialization(physics);
  rm->SetUserInitialization(new Actions);
  rm->Initialize();
  G4NCrystal::install();
  const long long chunk = 1000000;
  for (long long done = 0; done < histories; done += chunk) {
    rm->BeamOn(static_cast<G4int>(std::min(chunk, histories - done)));
    std::cout << "histories " << std::min(done + chunk, histories) << "/" << histories << std::endl;
  }
  writeImage(out + "_scatter.bin", gScatter);
  writeImage(out + "_primary.bin", gPrimary);
  std::ofstream info(out + "_info.txt");
  info << "histories " << histories << "\nseed " << seed << "\nrows " << gScene.rows << "\ncols " << gScene.cols
       << "\nphysics QGSP_BIC_HP + G4NCrystal::install (NCrystal below 2 eV)\n";
  delete rm;
  return 0;
}
