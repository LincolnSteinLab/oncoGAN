suppressMessages(library(argparse))
suppressMessages(library(dplyr))
suppressMessages(library(ggplot2))

# CLI options
parser <- ArgumentParser()
parser$add_argument("--cna",
                    help = "TSV file with CNA oputput")
parser$add_argument("--prefix",
                    help = "Prefix to use for the plot images")
args <- parser$parse_args()

# Open CNA results
tb <- read.delim(args$cna) %>%
  dplyr::mutate(clone = if ("clone" %in% names(.)) clone else "C0",
                chrom = sub("^chr", "", chrom),
                chrom = factor(chrom,
                               levels = c(1:22, "X", "Y")))

# Create chromosome positions
pad_tb <- tb %>%
  dplyr::group_by(chrom) %>%
  dplyr::summarise(chr_length = max(end),
                   .groups = "drop") %>%
  dplyr::arrange(chrom) %>%
  dplyr::mutate(chr_cumstart = cumsum(as.numeric(lag(chr_length, default = 0))),
                chr_cumend = lead(chr_cumstart),
                chr_cumend = ifelse(is.na(chr_cumend),
                                    chr_cumstart+chr_length,
                                    chr_cumend)) %>%
  dplyr::select(chrom, chr_cumstart, chr_cumend)

# Extract variables
tumor <- tb$tumor[1]
sample_id <- tb$sample_id[1]

plot_cna <- function(cna_tb, title, subtitle = NULL) {

  # Y axis scale (one extra CN above the highest one)
  y_max <- ceiling(max(cna_tb$cn_H1, cna_tb$cn_H2)) + 1
  y_breaks <- pretty(c(0, y_max))
  y_breaks <- y_breaks[y_breaks <= y_max]
  # Haplotypes are slightly separated to see both lines when they have the same CN. The separation is relative to the Y axis scale, so the lines stay close to their real value
  hap_pad <- 0.012 * y_max
  x_pad <- 10^7.8

  # Process CNAs
  gg_tb <- cna_tb %>%
    dplyr::left_join(pad_tb %>% dplyr::select(chrom, chr_cumstart),
                     by = "chrom") %>%
    dplyr::mutate(start = start + chr_cumstart,
                  end = end + chr_cumstart,
                  cn_H1 = cn_H1 + hap_pad,
                  cn_H2 = cn_H2 - hap_pad) %>%
    dplyr::select(-sample_id, -tumor, -chr_cumstart) %>%
    tidyr::pivot_longer(cols = c(cn_H1, cn_H2),
                        names_to = "haplotype",
                        values_to = "cn") %>%
    dplyr::mutate(haplotype = factor(haplotype,
                                  levels = c("cn_H1", "cn_H2"),
                                  labels = c("Haplotype 1", "Haplotype 2")))

  # Plot
  gg <- gg_tb %>%
    ggplot() +
    ## CNAs
    geom_segment(aes(x = start, xend = end,
                     y = cn,
                     color = haplotype),
                 linewidth = 0.8) +
    ## Chrom separation line
    geom_segment(data = pad_tb %>% dplyr::filter(chrom != "1"),
                 aes(x = chr_cumstart,
                     y = -0.04 * y_max, yend = y_max),
                 linetype = "dashed", linewidth = 0.2,
                 color = "darkgrey") +
    ## Chrom names
    geom_text(data = pad_tb %>%
                dplyr::mutate(label_y = rep(c(1.05 * y_max, 1.11 * y_max),
                                            length.out = nrow(pad_tb))),
              aes(x = chr_cumstart+(chr_cumend-chr_cumstart)/2,
                  y = label_y,
                  label = chrom),
              size = 2,
              color = "#00000090") +
    ## X axis line
    geom_segment(x = 0, xend = max(gg_tb$end),
                 y = -0.06 * y_max,
                 inherit.aes = FALSE, linewidth = 0.3) +
    ## Y axis line
    geom_segment(x = -x_pad,
                 y = 0, yend = y_max,
                 inherit.aes = FALSE, linewidth = 0.3) +
    ## Coordinate options
    coord_cartesian(xlim = c(-x_pad, max(gg_tb$end)),
                    ylim = c(-0.06 * y_max, 1.13 * y_max)) +
    scale_x_continuous(expand = c(0, 0)) +
    scale_y_continuous(expand = c(0, 0),
                       breaks = y_breaks) +
    ## Other aesthetic options
    scale_color_manual(values = c("#4f9b8f", "#e8a66c")) +
    labs(title = title,
         subtitle = subtitle,
         x = "Genome",
         y = "CNA",
         color = "") +
    ## Theme options
    theme_minimal() +
    theme(plot.title = element_text(hjust = 0.5, size = 11),
          plot.subtitle = element_text(hjust = 0.5, size = 9),
          panel.grid = element_blank(),
          axis.title = element_text(size = 9),
          axis.text.x = element_blank(),
          axis.text.y = element_text(size = 7),
          axis.ticks.y = element_line(linewidth = 0.3),
          strip.text.y.right = element_text(angle = 0, size = 9),
          legend.text = element_text(size = 6),
          legend.position = "top")

  ## One panel per clone, with its name at the right
  if (is.null(subtitle)) {
    gg <- gg + facet_wrap(~clone, ncol = 1, strip.position = "right")
  }

  return(gg)
}

# Clones (one panel each)
clones_tb <- tb %>% dplyr::filter(clone != "global")
n_clones <- length(unique(clones_tb$clone))
ggsave(paste0(args$prefix, "_clones.png"),
       plot = plot_cna(clones_tb, paste(tumor, sample_id, sep = " - ")),
       width = 7, height = 1 + 2.5*n_clones, dpi = 1000)

# Global profile (all the clones combined by their fraction of tumor cells)
global_tb <- tb %>% dplyr::filter(clone == "global")
if (nrow(global_tb) > 0) {
  ggsave(paste0(args$prefix, "_global.png"),
         plot = plot_cna(global_tb, paste(tumor, sample_id, sep = " - "), "Global"),
         width = 7, height = 3.5, dpi = 1000)
}
