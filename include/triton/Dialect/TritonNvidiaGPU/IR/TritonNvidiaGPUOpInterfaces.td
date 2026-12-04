#ifndef TRITON_NVIDIAGPU_OP_INTERFACES
#define TRITON_NVIDIAGPU_OP_INTERFACES

include "mlir/IR/OpBase.td"

def TMAOpInterface : OpInterface<"TMAOpInterface"> {
  let description = [{
    Common interface for asynchronous TMA operations.
  }];

  let cppNamespace = "::mlir::triton::nvidia_gpu";

  let methods = [
    InterfaceMethod<
      /*desc=*/"Get the tensor descriptor",
      /*retType=*/"::mlir::Value",
      /*methodName=*/"getDesc",
      /*args=*/(ins)>,
  ];
}

def AsyncLoadOpInterface : OpInterface<"AsyncLoadOpInterface"> {
  let description = [{
    Common interface for asynchronous global-to-shared loads with barrier completion.
  }];

  let cppNamespace = "::mlir::triton::nvidia_gpu";

  let methods = [
    InterfaceMethod<
      /*desc=*/"Get the destination memory descriptor",
      /*retType=*/"::mlir::Value",
      /*methodName=*/"getResult",
      /*args=*/(ins)>,
    InterfaceMethod<
      /*desc=*/"Get the completion barrier",
      /*retType=*/"::mlir::Value",
      /*methodName=*/"getBarrier",
      /*args=*/(ins)>,
    InterfaceMethod<
      /*desc=*/"Get the completion barrier operand",
      /*retType=*/"::mlir::OpOperand&",
      /*methodName=*/"getBarrierMutable",
      /*args=*/(ins)>,
    InterfaceMethod<
      /*desc=*/"Get the predicate",
      /*retType=*/"::mlir::Value",
      /*methodName=*/"getPred",
      /*args=*/(ins)>,
    InterfaceMethod<
      /*desc=*/"Return true if this load uses multicast",
      /*retType=*/"bool",
      /*methodName=*/"getMulticast",
      /*args=*/(ins)>,
  ];
}

def TMALoadLikeOpInterface : OpInterface<"TMALoadLikeOpInterface", [TMAOpInterface, AsyncLoadOpInterface]> {
  let cppNamespace = "::mlir::triton::nvidia_gpu";
}

def AsyncStoreOpInterface : OpInterface<"AsyncStoreOpInterface"> {
  let description = [{
    Common interface for asynchronous stores that read shared memory and commit
    to the bulk async-group queue.
  }];

  let cppNamespace = "::mlir::triton::nvidia_gpu";

  let methods = [
    InterfaceMethod<
      /*desc=*/"Get the source memory descriptor",
      /*retType=*/"::mlir::Value",
      /*methodName=*/"getSrc",
      /*args=*/(ins)>,
    InterfaceMethod<
      /*desc=*/"Get mutable source memory descriptor",
      /*retType=*/"::mlir::OpOperand&",
      /*methodName=*/"getSrcMutable",
      /*args=*/(ins)>,
  ];
}

def TMAStoreLikeOpInterface : OpInterface<"TMAStoreLikeOpInterface", [TMAOpInterface, AsyncStoreOpInterface]> {
  let cppNamespace = "::mlir::triton::nvidia_gpu";
}

def MMAv5OpInterface : OpInterface<"MMAv5OpInterface"> {
  let description = [{
     This interface is implemented by MMAv5 dot and dot scaled ops.
  }];

  let cppNamespace = "::mlir::triton::nvidia_gpu";

  // We can add more methods as needed.
  let methods = [
    InterfaceMethod<"Return the A operand.",
                    "::mlir::TypedValue<::mlir::triton::gpu::MemDescType>",
                    "getA">,
    InterfaceMethod<"Return the B operand.",
                    "::mlir::TypedValue<::mlir::triton::gpu::MemDescType>",
                    "getB">,
    InterfaceMethod<"Return the optional sparsity metadata operand.",
                    "::mlir::TypedValue<::mlir::triton::gpu::MemDescType>",
                    "getSparsityMetadata", (ins), [{}],
                    /*defaultImpl=*/[{ return {}; }]>,
    InterfaceMethod<"Return the accumulator init flag.",
                    "::mlir::Value",
                    "useAccumulator">,
    InterfaceMethod<"Set the accumulator init flag.",
                    "void",
                    "setUseAccumulator",
                    (ins "::mlir::Value":$flag)>,
    InterfaceMethod<"Return the completion barriers of this MMAv5 op.",
                    "::mlir::ValueRange",
                    "getCompletionBarriers">,
    InterfaceMethod<"Return the completion barrier predicates of this MMAv5 op.",
                    "::mlir::ValueRange",
                    "getCompletionBarrierPreds">,
    InterfaceMethod<"Return the completion descriptor operands of this MMAv5 op.",
                    "::llvm::SmallVector<::mlir::Value>",
                    "getCompletionDescs">,
    InterfaceMethod<"Associate a new completion barrier to this MMAv5 op.",
                    "void",
                    "addCompletionBarrier",
                    (ins "::mlir::Value":$barrier, "::mlir::Value":$pred)>,
    InterfaceMethod<"Return true if this MMAv5 op uses multicast completion metadata.",
                    "bool",
                    "getMulticast">,
    InterfaceMethod<"Return the accumulator.",
                    "::mlir::TypedValue<::mlir::triton::gpu::MemDescType>",
                    "getAccumulator">,
    InterfaceMethod<"Set the accumulator.",
                    "void",
                    "setAccumulator",
                    (ins "::mlir::Value":$accum)>,
    InterfaceMethod<"Return the predicate of this op.",
                    "::mlir::Value",
                    "getPredicate">,
    InterfaceMethod<"Set the predicate of this op.",
                    "void",
                    "setPredicate",
                    (ins "::mlir::Value":$pred)>,
    InterfaceMethod<"Get the memory dependencies of the accumulator.",
                    "::mlir::Value",
                    "getAccDep">,
    InterfaceMethod<"Get the mutable memory dependencies of the accumulator.",
                    "::mlir::MutableOperandRange",
                    "getAccDepMutable">,
    InterfaceMethod<"Get the produced write dependency of the accumulator.",
                    "::mlir::Value",
                    "getToken">,
    InterfaceMethod<"Indicate that this MMA op executes asynchronously.",
                    "void",
                    "setIsAsync",
                    (ins "bool":$isAsync)>,
    InterfaceMethod<"Return true if this MMA op uses two CTAs.",
                    "bool",
                    "getTwoCtas">,
    InterfaceMethod<"Return true if this MMA op executes asynchronously.",
                    "bool",
                    "isAsync">
  ];

  let verify = [{
    return ::mlir::triton::nvidia_gpu::impl::verifyMMAv5Op($_op);
  }];
}
#endif // TRITON_NVIDIAGPU_OP_INTERFACES
