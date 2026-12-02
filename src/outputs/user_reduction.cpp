//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file user_reduction.cpp
//! \brief <outputN> file_type = red, variable = <name> (research R-297/R-298): one text row
//! per output, "time cycle col1 col2 ...", of the problem generator's reduction <name>
//! (ProblemGenerator::user_red_func), appended by rank 0 to <basename>.<id>.red. Columns
//! are written with %.17e (round-trip exact) unless data_format is given. The header (one
//! "# [n]=label" line) is written once per run segment, so a restarted segment repeats it;
//! readers take the later row on duplicate times (as the .hst files). The output reads the
//! state only (the pgen function must not write it); its cadence and restart bookkeeping
//! (last_time in the restart's parameter copy) are the ordinary output machinery's.

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "pgen/pgen.hpp"
#include "outputs.hpp"

UserReductionOutput::UserReductionOutput(ParameterInput *pin, Mesh *pm,
                                         OutputParameters op) : BaseTypeOutput(pin, pm, op) {
  if (pm->pgen->user_red_func == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<" << op.block_name << "> file_type = red needs a problem generator that "
              << "enrolls user_red_func" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // outputs.cpp sets data_format with GetOrAddString (default "%12.5e", prepended " "):
  // keep a user's format, else round-trip precision
  if (out_params.data_format == " %12.5e") out_params.data_format = " %.17e";
}

void UserReductionOutput::LoadOutputData(Mesh *pm) {
  labels.clear();
  values.clear();
  (pm->pgen->user_red_func)(out_params.variable, labels, values, pm);
  if (labels.size() != values.size()) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "user reduction '" << out_params.variable << "': " << labels.size()
              << " labels but " << values.size() << " values" << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

void UserReductionOutput::WriteOutputFile(Mesh *pm, ParameterInput *pin) {
  if (global_variable::my_rank == 0) WriteRow(pm);
  // every rank: the cadence counter (as history.cpp), saved in the restart's parameter copy
  if (out_params.last_time < 0.0) {
    out_params.last_time = pm->time;
  } else {
    out_params.last_time += out_params.dt;
  }
  pin->SetReal(out_params.block_name, "last_time", out_params.last_time);
}

void UserReductionOutput::WriteRow(Mesh *pm) {
  std::string fname = out_params.file_basename + "." + out_params.file_id + ".red";
  FILE *pf = std::fopen(fname.c_str(), "a");
  if (pf == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Output file '" << fname << "' could not be opened" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (!header_written) {
    std::fprintf(pf, "# AthenaK user reduction '%s'\n#  [1]=time [2]=cycle",
                 out_params.variable.c_str());
    for (size_t n = 0; n < labels.size(); ++n) {
      std::fprintf(pf, " [%d]=%s", static_cast<int>(n) + 3, labels[n].c_str());
    }
    std::fprintf(pf, "\n");
    header_written = true;
  }
  std::fprintf(pf, out_params.data_format.c_str(), pm->time);
  std::fprintf(pf, " %d", pm->ncycle);
  for (Real v : values) std::fprintf(pf, out_params.data_format.c_str(), v);
  std::fprintf(pf, "\n");
  std::fclose(pf);
}
