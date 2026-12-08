module {
  irdl.dialect @uflx {
    irdl.operation @inverse {
      %matrix = irdl.base "!builtin.tensor"
      irdl.operands(matrix: %matrix)
      irdl.results(result: %matrix)
    }
    irdl.operation @det {
      %matrix = irdl.base "!builtin.tensor"
      %result = irdl.base "!builtin.tensor"
      irdl.operands(matrix: %matrix)
      irdl.results(result: %result)
    }
  }
}
