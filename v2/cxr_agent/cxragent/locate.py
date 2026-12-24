"""Where is it? A linear model per cell of RAD-DINO's image grid, taught by radiologists' boxes."""
import numpy as np

# Share of peaks inside the box, 5-fold test by patient, for maps that are sure (hottest cell at or above SURE).
# Unsure maps were right in only 41% (Atelectasis) and 49% (Pleural Effusion), so no place is shown for them.
HIT_RATE = {"Atelectasis": .69, "Cardiomegaly": 1.00, "Pleural Effusion": .80}
SURE = {"Atelectasis": .48, "Cardiomegaly": 0.0, "Pleural Effusion": .73}


def place(n=12):
    """Position inputs of each cell: x, y, x2, y2, xy, from -1 to 1."""
    c = (np.arange(n) + .5) / n * 2 - 1
    y, x = np.meshgrid(c, c, indexing="ij")
    return np.stack([x, y, x ** 2, y ** 2, x * y], -1).astype(np.float32)


def to_picture(point, size):
    """The grid covers only the centre square of the picture. Turn a point of the grid into a point of the whole picture (size = width, height)."""
    w, h = size
    side = min(w, h)
    return {"from_left": ((w - side) / 2 + point["from_left"] * side) / w, "from_top": ((h - side) / 2 + point["from_top"] * side) / h}


class Locator:
    def __init__(self, weights, bias, centre, scale):
        """weights: finding -> 773 numbers (768 features + 5 position inputs)."""
        self.weights, self.bias, self.centre, self.scale = weights, bias, centre, float(scale)

    def map(self, grid, finding):
        """grid: 12 x 12 x 768. Returns a 12 x 12 map of the chance that a cell lies in the box."""
        x = np.concatenate([(np.asarray(grid, np.float32) - self.centre) / self.scale, place(grid.shape[0])], -1)
        return 1 / (1 + np.exp(-(x @ self.weights[finding] + self.bias[finding])))

    def peak(self, grid, finding):
        """Centre of the hottest cell as a share of the grid's width and height (see to_picture)."""
        m = self.map(grid, finding)
        r, c = np.unravel_index(m.argmax(), m.shape)
        return {"from_left": float((c + .5) / m.shape[1]), "from_top": float((r + .5) / m.shape[0]), "sure": bool(m.max() >= SURE[finding])}

    def save(self, path):
        np.savez_compressed(path, centre=self.centre, scale=self.scale, names=np.array(list(self.weights)),
                            W=np.stack(list(self.weights.values())), b=np.array(list(self.bias.values())))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        n = [str(v) for v in z["names"]]
        return cls(dict(zip(n, z["W"])), dict(zip(n, map(float, z["b"]))), z["centre"], z["scale"])
