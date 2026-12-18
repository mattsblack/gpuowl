// Copyright (C) Mihai Preda.

#pragma once

#include "File.h"
#include "common.h"
#include <bit>
#include <cassert>
#include <cinttypes>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace fs = std::filesystem;

class Gpu;
class Proof;

struct ProofInfo {
  u32 power;
  u64 exp;
  string md5;
};

namespace proof {

array<u64, 4> hashWords(u64 E, const Words& words);

array<u64, 4> hashWords(u64 E, array<u64, 4> prefix, const Words& words);

string fileHash(const fs::path& filePath);

ProofInfo getInfo(const fs::path& proofFile);

// The header alone (power and exponent), without getInfo's MD5 of the whole file
struct Header { u32 power; u64 E; };
Header readHeader(const fs::path& proofFile);

// An unsigned 128-bit integer, just what the B exponents below need:  a 64-bit hash shifted left by at most the proof power.
// (Not U128.h's, which needs <intrin.h>.)
struct U128 {
  u64 lo{}, hi{};

  static U128 shl(u64 x, u32 s) {
    assert(s < 128);
    if (s == 0) { return {x, 0}; }
    if (s >= 64) { return {0, x << (s - 64)}; }
    return {x << s, x >> (64 - s)};
  }
  [[nodiscard]] bool bit(u32 b) const { return b < 64 ? (lo >> b) & 1 : b < 128 && ((hi >> (b - 64)) & 1); }
  [[nodiscard]] u32 bitLen() const { return hi ? 128 - u32(std::countl_zero(hi)) : 64 - u32(std::countl_zero(lo)); }
  [[nodiscard]] bool isZero() const { return !lo && !hi; }
  bool operator==(const U128&) const = default;
};

// The proof's folding of B, B_{i+1} = M_i^h_i * B_i^(2^s_i) with s_i = span_i % 2 (span_0 = E, span_{i+1} = (span_i + 1) / 2),
// expanded:  B_P = B_0^(2^T) * prod_i M_i^(h_i * 2^t_i), t_i = s_{i+1} + ... + s_{P-1}, T = s_0 + ... + s_{P-1}.  Every exponent
// has at most 64 + P bits, so B_P is one multi-exponentiation (Gpu::multiExpShamirGroupedDevice) in place of P exponentiations.
struct BShiftedExponents {
  U128 expB0;              // 2^T
  vector<U128> expM;       // h_i * 2^t_i
};
BShiftedExponents computeBShiftedExponents(u64 E, const vector<u64>& hashes);

// The span left after `power` halvings of E:  the final squarings of the verification, A_P^(2^span) == B_P
u64 finalSpan(u64 E, u32 power);

}

// The input of a proof verification, B and the middles M_i with their hashes h_i, available as soon as each is read:  a thread
// reads the file and chains the SHA-3 hashes while the GPU starts (Gpu construction, kernel compiles) and folds the earlier rounds.
// From a Proof already in memory only the hashing runs in the thread.  The accessors block until their item is ready, and rethrow
// a read error of the thread.
class ProofStreamLoader {
public:
  const u64 E;
  const u32 power;

  // Starts reading proofFile (its header is read here, and throws on a bad header)
  explicit ProofStreamLoader(const fs::path& proofFile);
  ProofStreamLoader(const fs::path& proofFile, proof::Header header);
  // Hashes the middles of proof (which must outlive this)
  explicit ProofStreamLoader(const Proof& proof);

  ~ProofStreamLoader();      // stops and joins the thread

  ProofStreamLoader(const ProofStreamLoader&) = delete;
  ProofStreamLoader& operator=(const ProofStreamLoader&) = delete;

  const Words& B();
  const Words& middle(u32 i);
  u64 hash(u32 i);           // h_i, the low 64 bits of the chained hash of B, M_0 .. M_i
  vector<u64> allHashes();   // waits for all of them

private:
  const Proof* src{};        // the in-memory proof, or null when reading a file
  fs::path path;
  Words ownB;
  vector<Words> ownMiddles;
  vector<u64> hashes;

  std::mutex mut;
  std::condition_variable cond;
  u32 nRead = 0;             // B counts as one:  B is ready at nRead >= 1, M_i at nRead >= i + 2
  u32 nHashed = 0;           // h_i is ready at nHashed > i
  std::exception_ptr error;

  std::jthread worker;       // last, so that it starts after (and stops before) the members it uses

  void run(std::stop_token stop);
  void waitFor(auto ready);
  const Words& bRef() const;
  const Words& middleRef(u32 i) const;
};

class Proof {  
public:
  const u64 E;
  const Words B;
  const vector<Words> middles;

  /*Example header:
    PRP PROOF\n
    VERSION=2\n
    HASHSIZE=64\n
    POWER=8\n
    NUMBER=M216091\n
  */
  static const constexpr char* HEADER_v2 = "PRP PROOF\nVERSION=2\nHASHSIZE=64\nPOWER=%u\nNUMBER=M%" PRIu64 "%c";

  static Proof load(const fs::path& path);

  void save(const fs::path& proofResultDir) const;

  [[nodiscard]] fs::path file(const fs::path& proofDir) const;

  // hashes:  the expected h_i (those of the proof's generation), checked when given
  bool verify(Gpu *gpu, const vector<u64>& hashes = {}) const;

  // Verify the proof in proofFile, streamed (ProofStreamLoader) while the GPU works
  static bool verifyFile(Gpu *gpu, const fs::path& proofFile, const vector<u64>& hashes = {});

  // The verification of Proof::verify before the device-resident one (Gpu::verifyProofDevice):  each round's A and B
  // exponentiated through host memory.  Used when the device has no room for the tables, and with -use PROOF_FAST=0.
  static bool verifyLegacy(Gpu *gpu, ProofStreamLoader& src, const vector<u64>& hashes);
};

class ProofSet {
public:
  const u64 E;
  u32 power;
  
private:  
  vector<u64> points;

  void rebuildPoints();
  
  bool isValidTo(u64 limitK) const;

  static bool canDo(u64 E, u32 power, u64 currentK);

  mutable decltype(points)::const_iterator cacheIt;

  bool fileExists(u64 k) const;

  static fs::path proofPath(u64 E) { return fs::path(to_string(E)) / "proof"; }
public:
  
  static u32 bestPower(u64 E);
  static u32 effectivePower(u64 E, u32 power, u64 currentK);
  static double diskUsageGB(u64 E, u32 power);
  static bool isInPoints(u64 E, u32 power, u64 k);
  
  ProofSet(u64 E, u32 power);

  u64 next(u64 k) const;

  static void save(u64 E, u32 power, u64 k, const Words& words);
  static Words load(u64 E, u32 power, u64 k);

  void save(u64 k, const Words& words) const { return save(E, power, k, words); }
  Words load(u64 k) const { return load(E, power, k); }

  void reducePower();
  std::pair<Proof, vector<u64>> computeProof(Gpu *gpu) const;
};
