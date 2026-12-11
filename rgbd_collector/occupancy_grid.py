"""Build a rolling 2D occupancy grid from timestamped laser rays and odometry."""

from io import BytesIO
import math

from PIL import Image


def line_cells(start, end):
    """Yield the grid cells on an integer Bresenham ray, excluding its endpoint."""
    x, y = start
    tx, ty = end
    dx, dy = abs(tx - x), -abs(ty - y)
    sx, sy = (1 if x < tx else -1), (1 if y < ty else -1)
    error = dx + dy
    while (x, y) != (tx, ty):
        yield x, y
        step = 2 * error
        if step >= dy:
            error += dy
            x += sx
        if step <= dx:
            error += dx
            y += sy


class OccupancyGrid:
    resolution = 0.05
    max_ray_m = 18.0
    padding = 4

    def __init__(self, resolution=.05):
        self.resolution = resolution
        self.cells = {}
        self.bounds = None
        self.revision = 0
        self._preview = None

    def cell(self, x, y):
        return math.floor(x / self.resolution), math.floor(y / self.resolution)

    def integrate(self, origin, rays):
        """Apply one scan. Each cell gets at most one free/hit update per scan."""
        start = self.cell(*origin)
        clear, occupied = set(), set()
        x, y = origin
        for angle, distance, hit in rays:
            limited = min(distance, self.max_ray_m)
            end = self.cell(x + limited * math.cos(angle), y + limited * math.sin(angle))
            clear.update(line_cells(start, end))
            if hit and distance <= self.max_ray_m:
                occupied.add(end)
            else:
                clear.add(end)
        if not clear and not occupied:
            return False
        clear.difference_update(occupied)
        for cell in clear:
            self.cells[cell] = max(-6, self.cells.get(cell, 0) - 1)
        for cell in occupied:
            self.cells[cell] = min(6, self.cells.get(cell, 0) + 3)
        touched = clear | occupied
        min_x = min(point[0] for point in touched)
        max_x = max(point[0] for point in touched)
        min_y = min(point[1] for point in touched)
        max_y = max(point[1] for point in touched)
        if self.bounds is not None:
            x0, y0, x1, y1 = self.bounds
            min_x, min_y = min(min_x, x0), min(min_y, y0)
            max_x, max_y = max(max_x, x1), max(max_y, y1)
        self.bounds = min_x, min_y, max_x, max_y
        self.revision += 1
        self._preview = None
        return True

    def _padded_bounds(self):
        x0, y0, x1, y1 = self.bounds
        return x0 - self.padding, y0 - self.padding, x1 + self.padding, y1 + self.padding

    def geometry(self):
        if self.bounds is None:
            return None
        x0, y0, x1, y1 = self._padded_bounds()
        return {
            "revision": self.revision, "resolution": self.resolution,
            "width": x1 - x0 + 1, "height": y1 - y0 + 1,
            "origin": [round(x0 * self.resolution, 5), round(y0 * self.resolution, 5)],
        }

    def _raster(self, *, preview=False):
        x0, _, _, y1 = self._padded_bounds()
        size = self.geometry()
        if preview:
            image = Image.new("RGBA", (size["width"], size["height"]))
            free, occupied = (111, 154, 145, 112), (230, 238, 231, 255)
        else:
            image = Image.new("L", (size["width"], size["height"]), 205)
            free, occupied = 254, 0
        pixels = image.load()
        for (x, y), value in self.cells.items():
            if value:
                pixels[x - x0, y1 - y] = occupied if value > 0 else free
        return image

    def preview(self):
        if self.bounds is None:
            return None
        if self._preview is None:
            with BytesIO() as output:
                self._raster(preview=True).save(output, format="PNG")
                self._preview = output.getvalue()
        return self._preview

    def save(self, folder):
        geometry = self.geometry()
        if geometry is None:
            return
        self._raster().save(folder / "map.png")
        x, y = geometry["origin"]
        (folder / "map.yaml").write_text(
            "image: map.png\nmode: trinary\n"
            f"resolution: {self.resolution}\norigin: [{x}, {y}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n",
            encoding="utf-8",
        )

