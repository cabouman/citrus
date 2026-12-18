// Geant4 + NCrystal projections of a phantom of coaxial cylinders in a parallel neutron beam, every view of a scan.
//
//   neutron_ct_g4 <scene.txt> <histories_per_view> <seed> <out_prefix> [first_view] [num_views]
//
// The phantom is exact cylinders along z (no voxels): a cylinder may hold others, and a tube (inner radius > 0) leaves
// its hole to its mother. It sits in a vacuum envelope cylinder; a neutron leaving the envelope flies straight, so it
// is projected onto the view's panel plane there and killed. Per view the source fires neutrons along the beam,
// uniformly over the panel, with the Maxwellian flux spectrum E exp(-E / kT); one that misses the envelope is counted
// as primary at once. A neutron reaching the panel at angle
// theta to its normal counts with the screen's absorption probability 1 - exp(-tau(E) / cos(theta)) (tau tabulated in
// the scene), as primary (source direction and energy) or scattered. Physics as neutron_g4: QGSP_BIC_HP with NCrystal
// below 2 eV. Writes <out_prefix>_primary.bin, <out_prefix>_scatter.bin (float64 [views, rows, cols]) and
// <out_prefix>_open.bin (float64 [views]: the expected open-beam signal per pixel, the mean normal-incidence response
// of the fired neutrons times histories / pixels).

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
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
#include "G4Tubs.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QGSP_BIC_HP.hh"
#include "Randomize.hh"
#include "G4NCrystal/G4NCrystal.hh"

namespace {

struct Cylinder {
  int mother;  // index of the containing cylinder, -1 for the envelope
  std::string material;  // NCrystal configuration with density
  double x, y, rmin, rmax;  // cm
};

struct View {
  G4ThreeVector beam, u, v, n, center;
};

struct Scene {
  double half_height = 0, envelope_radius = 0;
  int rows = 0, cols = 0;
  double drow = 0, dcol = 0, row_offset = 0, col_offset = 0;
  double emin_ev = 0, emax_ev = 0, kt_ev = 0;
  std::vector<Cylinder> cylinders;
  std::vector<View> views;
  std::vector<double> screen_ev, screen_tau;  // log-spaced energies and the screen's absorption depth at normal incidence
};

Scene gScene;
int gView = 0;
double gOpenSum = 0;  // sum of the normal-incidence response of the fired neutrons of the current view
std::vector<double> gScatter, gPrimary;
G4VPhysicalVolume* gWorld = nullptr;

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
    if (key == "height") s >> sc.half_height, sc.half_height *= 0.5;
    else if (key == "envelope_radius") s >> sc.envelope_radius;
    else if (key == "panel") s >> sc.rows >> sc.cols >> sc.drow >> sc.dcol >> sc.row_offset >> sc.col_offset;
    else if (key == "energy_ev") s >> sc.emin_ev >> sc.emax_ev >> sc.kt_ev;
    else if (key == "cylinder") {
      Cylinder c;
      s >> c.mother >> c.material >> c.x >> c.y >> c.rmin >> c.rmax;
      sc.cylinders.push_back(c);
    } else if (key == "view") {
      View w;
      w.beam = read3(s), w.u = read3(s), w.v = read3(s), w.n = read3(s), w.center = read3(s);
      sc.views.push_back(w);
    } else if (key == "screen") {
      double e, t;
      s >> e >> t;
      sc.screen_ev.push_back(e);
      sc.screen_tau.push_back(t);
    }
  }
  return sc;
}

// screen absorption probability at energy e (eV) and |cos theta| c, log-log interpolation of tau
double response(double e, double c) {
  const auto& E = gScene.screen_ev;
  const auto& T = gScene.screen_tau;
  double tau;
  if (e <= E.front()) tau = T.front() * std::sqrt(E.front() / e);
  else if (e >= E.back()) tau = T.back() * std::sqrt(E.back() / e);
  else {
    const size_t k = std::upper_bound(E.begin(), E.end(), e) - E.begin();
    const double w = std::log(e / E[k - 1]) / std::log(E[k] / E[k - 1]);
    tau = std::exp((1 - w) * std::log(T[k - 1]) + w * std::log(T[k]));
  }
  return 1.0 - std::exp(-tau / std::max(c, 1e-6));
}

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    const Scene& sc = gScene;
    auto* vacuum = G4NistManager::Instance()->FindOrBuildMaterial("G4_Galactic");
    auto* world = new G4LogicalVolume(new G4Box("world", 50 * cm, 50 * cm, 50 * cm), vacuum, "world");
    gWorld = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
    auto* envelope = new G4LogicalVolume(
        new G4Tubs("envelope", 0, sc.envelope_radius * cm, 10 * cm, 0, 360 * deg), vacuum, "envelope");
    new G4PVPlacement(nullptr, {}, envelope, "envelope", world, false, 0);
    std::vector<G4LogicalVolume*> logical;
    for (size_t i = 0; i < sc.cylinders.size(); ++i) {
      const Cylinder& c = sc.cylinders[i];
      auto* mat = G4NCrystal::createMaterial(c.material);
      auto* lv = new G4LogicalVolume(
          new G4Tubs("cyl" + std::to_string(i), c.rmin * cm, c.rmax * cm, sc.half_height * cm, 0, 360 * deg), mat,
          "cyl" + std::to_string(i));
      G4LogicalVolume* mother = c.mother < 0 ? envelope : logical.at(c.mother);
      const double mx = c.mother < 0 ? 0 : sc.cylinders[c.mother].x, my = c.mother < 0 ? 0 : sc.cylinders[c.mother].y;
      new G4PVPlacement(nullptr, G4ThreeVector(c.x - mx, c.y - my, 0) * cm, lv, "cyl" + std::to_string(i), mother,
                        false, 0, true);
      logical.push_back(lv);
    }
    return gWorld;
  }
};

class Generator : public G4VUserPrimaryGeneratorAction {
 public:
  Generator() : gun_(1) { gun_.SetParticleDefinition(G4Neutron::Definition()); }
  void GeneratePrimaries(G4Event* event) override {
    const Scene& sc = gScene;
    const View& w = sc.views[gView];
    const double hu = 0.5 * sc.cols * sc.dcol, hv = 0.5 * sc.rows * sc.drow;
    const double u0 = (2 * G4UniformRand() - 1) * hu - sc.col_offset;
    const double v0 = (2 * G4UniformRand() - 1) * hv - sc.row_offset;
    // on the plane through the axis normal to the beam, moved upstream out of the envelope
    const G4ThreeVector on_axis = w.center - w.center.dot(w.beam) * w.beam;
    const G4ThreeVector p = on_axis + u0 * w.u + v0 * w.v - (sc.envelope_radius + 1.0) * w.beam;
    double e;
    do {
      e = -sc.kt_ev * std::log(G4UniformRand() * G4UniformRand());
    } while (e < sc.emin_ev || e > sc.emax_ev);
    const double normal = std::abs(w.beam.dot(w.n)) / w.n.mag();
    gOpenSum += response(e, normal);
    if (std::abs(u0) >= sc.envelope_radius) {  // misses the envelope: an unscattered neutron at its pixel
      const int col = static_cast<int>(std::floor((u0 + sc.col_offset + hu) / sc.dcol));
      const int row = static_cast<int>(std::floor((v0 + sc.row_offset + hv) / sc.drow));
      if (col >= 0 && col < sc.cols && row >= 0 && row < sc.rows)
        gPrimary[(static_cast<size_t>(gView) * sc.rows + row) * sc.cols + col] += response(e, normal);
    }
    gun_.SetParticlePosition(p * cm);
    gun_.SetParticleMomentumDirection(w.beam);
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
    if (post->GetStepStatus() != fGeomBoundary || post->GetPhysicalVolume() != gWorld) return;
    if (step->GetPreStepPoint()->GetPhysicalVolume()->GetName() != "envelope") return;  // entering, not leaving
    G4Track* track = step->GetTrack();
    track->SetTrackStatus(fStopAndKill);
    const Scene& sc = gScene;
    const View& w = sc.views[gView];
    const G4ThreeVector p = post->GetPosition() / cm, d = post->GetMomentumDirection();
    const double dn = d.dot(w.n);
    if (std::abs(dn) < 1e-12) return;
    const double t = (w.center - p).dot(w.n) / dn;
    if (t <= 0) return;  // flying away from the panel plane
    const G4ThreeVector hit = p + t * d - w.center;
    const double u = hit.dot(w.u) + sc.col_offset, v = hit.dot(w.v) + sc.row_offset;
    const int col = static_cast<int>(std::floor((u + 0.5 * sc.cols * sc.dcol) / sc.dcol));
    const int row = static_cast<int>(std::floor((v + 0.5 * sc.rows * sc.drow) / sc.drow));
    if (col < 0 || col >= sc.cols || row < 0 || row >= sc.rows) return;
    const double e = post->GetKineticEnergy() / eV;
    const double weight = response(e, std::abs(dn) / w.n.mag());
    const bool unscattered = track->GetParentID() == 0 &&
                             (d - track->GetVertexMomentumDirection()).mag() < 1e-12 &&
                             std::abs(post->GetKineticEnergy() - track->GetVertexKineticEnergy()) <
                                 1e-12 * track->GetVertexKineticEnergy();
    const size_t k = (static_cast<size_t>(gView) * sc.rows + row) * sc.cols + col;
    (unscattered ? gPrimary : gScatter)[k] += weight;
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

void writeArray(const std::string& path, const double* data, size_t n) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(data), n * sizeof(double));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: neutron_ct_g4 <scene.txt> <histories_per_view> <seed> <out_prefix> [first_view] [num_views]\n";
    return 1;
  }
  gScene = readScene(argv[1]);
  const long long histories = std::stoll(argv[2]);
  const long seed = std::stol(argv[3]);
  const std::string out = argv[4];
  const int first = argc > 5 ? std::stoi(argv[5]) : 0;
  const int count = argc > 6 ? std::stoi(argv[6]) : static_cast<int>(gScene.views.size()) - first;
  const size_t pixels = static_cast<size_t>(gScene.rows) * gScene.cols;
  const size_t V = gScene.views.size();
  G4Random::setTheSeed(seed);
  gScatter.assign(V * pixels, 0.0);
  gPrimary.assign(V * pixels, 0.0);
  std::vector<double> open(V, 0.0);
  auto* rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::SerialOnly);
  rm->SetUserInitialization(new Detector);
  rm->SetUserInitialization(new QGSP_BIC_HP(0));
  rm->SetUserInitialization(new Actions);
  rm->Initialize();
  G4NCrystal::install();
  for (int k = first; k < first + count; ++k) {
    gView = k;
    gOpenSum = 0;
    rm->BeamOn(static_cast<G4int>(histories));
    open[k] = gOpenSum / static_cast<double>(pixels);
    std::cout << "view " << k << " done" << std::endl;
  }
  writeArray(out + "_primary.bin", gPrimary.data(), gPrimary.size());
  writeArray(out + "_scatter.bin", gScatter.data(), gScatter.size());
  writeArray(out + "_open.bin", open.data(), open.size());
  std::ofstream info(out + "_info.txt");
  info << "histories_per_view " << histories << "\nseed " << seed << "\nviews " << first << " " << count
       << "\nrows " << gScene.rows << "\ncols " << gScene.cols
       << "\nphysics QGSP_BIC_HP + G4NCrystal::install (NCrystal below 2 eV)\n";
  delete rm;
  return 0;
}
