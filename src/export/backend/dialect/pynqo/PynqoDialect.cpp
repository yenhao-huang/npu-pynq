//===- PynqoDialect.cpp - the pynqo dialect -------------------------------===//
#include "PynqoDialect.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"

using namespace mlir;
using namespace mlir::pynqo;

#include "PynqoDialect.cpp.inc"

void PynqoDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "PynqoOps.cpp.inc"
      >();
}

#define GET_OP_CLASSES
#include "PynqoOps.cpp.inc"

LogicalResult GemmOp::verify() {
  const std::pair<Value, int64_t> shape[] = {
      {getM(), static_cast<int64_t>(getMaxM())},
      {getN(), static_cast<int64_t>(getMaxN())},
      {getK(), static_cast<int64_t>(getMaxK())}};
  const char *names[] = {"m", "n", "k"};
  for (int i = 0; i < 3; ++i) {
    if (shape[i].second < 1)
      return emitOpError("limit of ") << names[i] << " must be positive";
    if (auto value = getConstantIntValue(shape[i].first))
      if (*value < 1 || *value > shape[i].second)
        return emitOpError() << names[i] << " = " << *value << " is outside [1, "
                             << shape[i].second << "]";
  }
  for (auto [offset, name] : {std::pair<Value, const char *>{getA(), "a"}, {getB(), "b"},
                              {getC(), "c"}})
    if (auto value = getConstantIntValue(offset); value && *value < 0)
      return emitOpError() << "offset " << name << " = " << *value << " is negative";
  return success();
}
