import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        ret = []
        mx = np.max(z)
        for val in z:
            ret.append(np.exp(val - mx))
        tot = np.sum(ret)
        for i in range(len(ret)):
            ret[i] = np.round(ret[i] / tot, 4)
        return ret
            
